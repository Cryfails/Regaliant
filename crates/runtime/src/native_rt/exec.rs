//! `DS_NATIVE_EXEC=verify` (with the shadow, `DS_NATIVE_SHADOW=1`, and front
//! end 4's held pages off, `DS_C4=0`): the native executor beside the
//! translated renderer, stage 1 of NATIVE-DESIGN.md 7a-7d. The shadow's walk
//! turns each submission into ops (dispatches of programs that bind buffers
//! only, CP writes, waits, DMA copies and fills, flips) with the memory
//! rule's uploads ([`Rule`]); a thread of its own runs them on the native
//! device (`native::exec`), each title queue from a cursor of its own.
//! Nothing reaches guest memory or the title.
//!
//! Every `DS_NATIVE_EXEC_CHECK` flips (default 60) the title is held at two
//! frame ends in a row while main's queues and the executor finish their
//! work: at the first the executor's state is synced from guest memory (the
//! pages it owns and its labels; what it had not run yet is dropped), at the
//! second the pages its work wrote in that one frame are compared with guest
//! memory (the translated renderer's results there: front end 2 writes every
//! GPU write back) and synced again. A line per check (`native exec:`).

use super::shadow::Prog;
use ::native::exec::{Exec, Groups, Pipe};
use ::native::pm4::op;
use ::native::record::{View, Writer};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC").ok().as_deref() == Some("verify"))
}

/// Stage 2: compute dispatches with images, samplers and T# tables run too
/// (`DS_NATIVE_EXEC_IMAGES=0`: stage 1's buffers only).
fn images_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_IMAGES").ok().as_deref() != Some("0"))
}

/// The executor runs every frame (`DS_NATIVE_EXEC_CONTINUOUS=1`); else only
/// the checked frame, between a held sync and its check: every sync resets
/// its state, so the frames between were work only (with draws it rendered
/// the whole scene beside main on one GPU and fell behind).
/// Every frame drawn: main's textures shared with the executor (main's image memory exported, the
/// executor's images of textures made over it: no copies of them, no fills;
/// `DS_NATIVE_SHARE_TEXTURES=0` off). Main's allocator reads it (`gpu::slab::exporting`). Never
/// with native textures (`super::tex`: the executor's textures are its own).
pub fn shares_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && continuous() && !super::tex::on() && std::env::var("DS_NATIVE_SHARE_TEXTURES").ok().as_deref() != Some("0"))
}

pub(crate) fn continuous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_CONTINUOUS").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_EXEC_DEPTH_BISECT=<texels>` with `DS_NATIVE_EXEC_TRACE_DEPTH`: the
/// checks halve the number of draws into the traced depth surface the
/// executor runs until they find the first draw after which its depth is
/// nearer than main's whole frame's anywhere (a draw the executor places
/// wrong; a static scene assumed). The draw is then traced as the first ones.
fn depth_bisect_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| trace_depth() != 0 && std::env::var("DS_NATIVE_EXEC_DEPTH_BISECT").ok().and_then(|v| v.trim().parse::<u64>().ok()).is_some_and(|n| n > 0))
}

/// The draw into the traced depth surface (its number in the checked frame,
/// from 1) the six draws `DS_NATIVE_EXEC_TRACE_DEPTH` traces start at
/// (`DS_NATIVE_EXEC_TRACE_DEPTH_FROM`, default 1).
fn trace_depth_from() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_DEPTH_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1).max(1))
}

/// Which draws into the traced depth surface `DS_NATIVE_EXEC_TRACE_DEPTH`
/// traces and dumps: of the vertex programs `DS_NATIVE_EXEC_TRACE_DEPTH_VS=<hash>+<hash>`
/// only (any when unset), indirect ones only (`_INDIRECT=1`), how many a
/// checked frame (`_COUNT`, default 6), and the dumps after how many checked
/// frames with draws into it (`_SKIP`, default 0: the first).
/// `DS_NATIVE_EXEC_TRACE_FILLS=1`: the order report also names each image a
/// zero fill over its memory cleared (`Run::image_fill`), where it ran.
fn trace_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_FILLS").ok().as_deref() == Some("1"))
}

fn trace_depth_vs() -> &'static [u64] {
    static N: OnceLock<Vec<u64>> = OnceLock::new();
    N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_DEPTH_VS").unwrap_or_default().split(['+', ',']).filter_map(|v| u64::from_str_radix(v.trim(), 16).ok()).collect())
}

fn trace_depth_indirect() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_DEPTH_INDIRECT").ok().as_deref() == Some("1"))
}

fn trace_depth_count() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_DEPTH_COUNT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6))
}

fn trace_depth_skip() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_DEPTH_SKIP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The bisection's measure: a draw count is wrong when more texels than this
/// come out nearer than main's (`DS_NATIVE_EXEC_DEPTH_BISECT=<texels>`; 1
/// for 100,000).
fn bisect_texels() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("DS_NATIVE_EXEC_DEPTH_BISECT").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(n) if n > 1 => n,
        _ => 100_000,
    })
}

/// The draw the bisection found (its number among the checked frame's draws
/// into the traced depth, from 1; 0 none yet).
static BISECT_TARGET: AtomicU64 = AtomicU64::new(0);

/// The depth surface whose draws the executor logs in its checked frames
/// (`DS_NATIVE_EXEC_TRACE_DEPTH=<hex base>`; main's `DS_TRACE_DEPTH_DRAWS`
/// logs its side).
pub(super) fn trace_depth() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_DEPTH").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0))
}

/// The depth surface's base the registers bind (as main's `depth_surface`), when it is
/// `trace_depth`'s.
fn traced_depth_bound(regs: &::native::pm4::Regs) -> bool {
    let want = trace_depth();
    if want == 0 {
        return false;
    }
    let r = |byte: u32| regs.get(::native::pm4::Space::Context, (byte - 0x28000) / 4);
    let (zinfo, sinfo) = (r(0x28040), r(0x28044));
    if zinfo & 3 == 0 && sinfo & 1 == 0 {
        return false;
    }
    let stencil_base = ((r(0x2804C) as u64) << 8) | ((r(0x2806C) as u64 & 0xFF) << 40);
    let base = if zinfo & 3 != 0 { ((r(0x28048) as u64) << 8) | ((r(0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
    base == want
}

/// The checked frame's submissions are held on the title side until its
/// flip, and their records and uploads made again then
/// (`DS_NATIVE_EXEC_HOLD_FRAME=0` turns it off): the title writes constants
/// and tables after it submits the work that reads them (a tenth of a
/// checked frame's records came out otherwise at its flip, the shadow
/// cascades' matrices among them), and main reads them when it runs the work.
fn hold_frame() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_HOLD_FRAME").ok().as_deref() != Some("0"))
}

/// Record words loaded from pages the executor owns come from its mirror on
/// the GPU (`Front::own_loads`; `DS_NATIVE_EXEC_OWN_LOADS=0` off).
fn own_loads_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_OWN_LOADS").ok().as_deref() != Some("0"))
}

/// Snapshots of the memory the work after each wait reads, taken when the
/// waited-for label is first set in guest memory (`Snap`;
/// `DS_NATIVE_EXEC_SNAPS=0` off), and the largest range one takes
/// (buffers past it are taken as the flip has them: vertex data, not a
/// pass's constants).
fn snaps_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SNAPS").ok().as_deref() != Some("0"))
}

/// (64 MiB: the main menu movie's buffer, which the title's CPU decodes into after submitting
/// its readers; at 256 KiB and at 16 MiB its pictures reached the executor half decoded, 0.5/255
/// off with blocks wrong along the top; at 64 MiB 0.012/255, 2026-11-28. Its cost: ~90 MB a
/// second copied at the menu.)
const SNAP_RANGE_MAX_DEFAULT: u64 = 64 << 20;

/// The largest range a snapshot takes (`DS_NATIVE_EXEC_SNAP_MAX_KIB` overrides; 64 MiB).
fn snap_range_max() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SNAP_MAX_KIB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(SNAP_RANGE_MAX_DEFAULT, |k| k << 10))
}

/// A wait of the held frame on a label in memory, and the pages the work
/// after it reads (not the executor's own), copied when guest memory first
/// satisfies the wait (`watch`). The title fills small parameter blocks
/// after it submits the work that reads them, sets a label the work waits
/// for, and reuses the blocks once the GPU is past them: neither the walk
/// nor the frame's flip holds each block's value (a copy kernel's block
/// changed by the flip, its output then main's otherwise), the moment its
/// label is set does.
struct Snap {
    /// Alone mode: the walk's flip it was made at (`ww::peek_since`).
    ww_epoch: u64,
    addr: u64,
    wide: bool,
    func: u32,
    reference: u64,
    mask: u64,
    /// Page intervals the work after the wait reads (the executor's own pages left out), and
    /// those already listed. (Pages one by one, a 64 MiB range 16,384 of them, cost the walk
    /// ~14 ms a flip at the main menu.)
    spans: Vec<(u64, u64)>,
    seen: HashSet<(u64, u64)>,
    /// Each span's pages' hashes as the walk knew the mirror's copies (0: unknown), beside
    /// `spans`: a page still the same when the label is met is not copied (the walk's upload,
    /// or the mirror, holds it already). Every frame drawn at the gate the snapshots copied ~310
    /// MB a flip, most of it unchanged since the walk.
    walk_hash: Vec<std::sync::Arc<Vec<u64>>>,
    /// When the walk made it (`watch`: a write since then that met the wait, in main's command
    /// processors' history, takes it late), and the label's value then.
    created: Instant,
    walk_value: Option<u64>,
    /// The pages copied (shared with the executor's upload of them: `snap_apply`).
    copied: HashMap<u64, std::sync::Arc<[u8]>>,
    /// The label set and the copy under way (outside the lock); `done` once it is complete.
    taking: bool,
    done: bool,
    /// Every frame drawn, a submission's start (`Front::begin`): taken only once main's command
    /// processor has begun the submission (queue, its index there): the CPU writes some of what
    /// the work reads after submitting, with no wait before that work. `label`: a wait's (its
    /// label met). And the largest range it takes.
    cp: Option<(u32, u64)>,
    label: bool,
    max_range: u64,
    /// Every frame drawn: the executor's own pages (its work wrote them) the work after it reads
    /// and that work's frame had not written before (`Front::own_to_snaps`): those of them the
    /// write watch marks written by the CPU are taken too, and the walk reads them from guest
    /// memory again from then (`OWN_RETURNED`).
    own_spans: Vec<(u64, u64)>,
    own_seen: HashSet<(u64, u64)>,
    /// Every frame drawn: own pages the work after it writes again, the CPU having written them
    /// since (`Front::own_writes_to_snap`): taken unless unchanged since their last copy. (Their
    /// write-watch marks are dropped when the walk meets the write, so the snapshot does not look
    /// at those.)
    own_force: Vec<u64>,
    own_force_seen: HashSet<u64>,
    /// Every frame drawn: pages the executor's work wrote earlier in this frame that the work
    /// after it reads (`Front::own_to_snaps`), with the byte ranges (offsets in the page) that
    /// work wrote: those of the frame allocators, and others the write watch marks written by the
    /// CPU, are copied and applied but for those ranges (`merged`): the CPU's writes there land,
    /// the executor's own results stay.
    own_merge: Vec<(u64, Vec<(u32, u32)>)>,
    own_merge_seen: HashSet<u64>,
    merged: Vec<(u64, std::sync::Arc<[u8]>, Vec<(u32, u32)>)>,
    /// Taken late by the watcher (the label met and moved on between two looks): logged where
    /// the executor applies it, with the title's flip (diagnosis of single wrong frames).
    late: bool,
}

/// Every frame drawn: own pages a snapshot took for a CPU write, for the walk to read from guest
/// memory again (drained at each submission, `Front::begin`); the count of them and of the looks
/// put off for a take of main's under way.
static OWN_RETURNED: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
static SNAP_OWN_PAGES: AtomicU64 = AtomicU64::new(0);
static SNAP_OWN_MISSED: AtomicU64 = AtomicU64::new(0);
/// Each own page a snapshot took, the hash of its bytes then (`own_take`): the OS's marks stay
/// until main takes them, so the same page, unchanged, was taken again at every submission and
/// the snapshot thread fell behind (~240,000 pages in ~100 s, the executor's wait for snapshots
/// 6 -> 64 ms a flip, then it stalled, run -204954). And those skipped so.
/// With the hash, the snapshot that took the copy: it stands for the mirror's bytes only while no
/// write of the executor's work came after that snapshot's upload (`exec_write_seq`).
static OWN_LAST: parking_lot::Mutex<Option<HashMap<u64, (u64, u32)>>> = parking_lot::Mutex::new(None);
static SNAP_OWN_SAME: AtomicU64 = AtomicU64::new(0);

/// Each 64 KiB of the span, the snapshot sequence (`SNAP_NEXT`) when the walk last met a write of
/// the executor's work there (`note_exec_write`): snapshots made from then on upload after that
/// write. A page unchanged since its last copy (`OWN_LAST`) was skipped though the executor's
/// work had written the mirror's page since: the CPU's bytes there (the loading clouds' UI
/// constants, written the same as frames before) stayed the work's, and the clouds came back over
/// the scene for single frames at the arrival, run -025051.
static EXEC_WRITES: OnceLock<Vec<AtomicU32>> = OnceLock::new();
/// And the walk's flip of that write (`own_same`'s recycled memory).
static EXEC_WRITE_FLIPS: OnceLock<Vec<AtomicU32>> = OnceLock::new();

fn exec_writes() -> &'static [AtomicU32] {
    EXEC_WRITES.get_or_init(|| (0..(SPAN_END - SPAN_BASE) >> 16).map(|_| AtomicU32::new(0)).collect())
}

fn exec_write_flips() -> &'static [AtomicU32] {
    EXEC_WRITE_FLIPS.get_or_init(|| (0..(SPAN_END - SPAN_BASE) >> 16).map(|_| AtomicU32::new(0)).collect())
}

/// The walk met a write of the executor's work to pages [first, end).
fn note_exec_write(first: u64, end: u64) {
    let (a, b) = ((first << 12).max(SPAN_BASE), (end << 12).min(SPAN_END));
    if a >= b {
        return;
    }
    let (w, wf) = (exec_writes(), exec_write_flips());
    let seq = SNAP_NEXT.load(Ordering::SeqCst) as u32;
    let flip = WALK_FLIP.load(Ordering::Relaxed) as u32;
    for g in (a - SPAN_BASE) >> 16..((b - SPAN_BASE) + 0xFFFF) >> 16 {
        if let Some(x) = w.get(g as usize) {
            x.fetch_max(seq, Ordering::Relaxed);
        }
        if let Some(x) = wf.get(g as usize) {
            x.fetch_max(flip, Ordering::Relaxed);
        }
    }
}

/// The snapshot sequence of the last write of the executor's work the walk met in page `p`'s
/// 64 KiB: a copy taken by snapshot `k` stands for the mirror's bytes when `k` is at least this.
fn exec_write_seq(p: u64) -> u32 {
    let a = p << 12;
    if !(SPAN_BASE..SPAN_END).contains(&a) {
        return 0;
    }
    exec_writes().get(((a - SPAN_BASE) >> 16) as usize).map_or(0, |x| x.load(Ordering::Relaxed))
}

/// Page `p` (hash `h`) is in the mirror as its last copy left it: that copy was of these bytes and
/// no write of the executor's work came after its upload.
fn own_same(last: &HashMap<u64, (u64, u32)>, p: u64, h: u64) -> bool {
    // (`DS_NATIVE_EXEC_OWN_SEQ=1`: a copy stands only while no write of the executor's work came
    // after it. Off: unchanged since the last copy is enough. With it, gameplay grew colour glows
    // in 6 of 6 gate runs (runs -030506 to -034804) against 3 clean of 3 without (-022537, -025051, -035503): retaken every
    // frame from guest memory, pages the executor's work writes (the lights' lists, built in
    // another order than main's) took main's bytes beside the executor's.)
    // (`DS_NATIVE_EXEC_OWN_SEQ=2`: such a page taken again only when the executor's work last
    // wrote it two flips of the walk or more before; the glows came back with that too, gameplay
    // 178 of 191 frames over 12/255, run -040045.)
    last.get(&p).is_some_and(|&(h0, k0)| {
        h0 == h
            && match own_seq() {
                0 => true,
                1 => k0 >= exec_write_seq(p),
                2 => k0 >= exec_write_seq(p) || recent_exec_write(p),
                3 => k0 >= exec_write_seq(p) || !tagged_owned(p << 12),
                4 => k0 >= exec_write_seq(p) || recent_exec_write(p) || !tagged_owned(p << 12),
                // (Taken again unless main's GPU work wrote dwords of it back within the last
                // second: a page the GPU still writes (the lights' lists) holds the GPU's data,
                // one it wrote long ago (memory the CPU has again) the CPU's.)
                _ => k0 >= exec_write_seq(p) || crate::gpu::resident::written_back_within(p << 12, 1000),
            }
    })
}

/// `DS_NATIVE_EXEC_OWN_SEQ`: 0 (default) a copy stands while its bytes are unchanged, 1 also only
/// while no write of the executor's work came after it, 2 that or the executor's work last
/// wrote its 64 KiB in the walk's last flip or this one, 3 rule 1 for the TaggedArenas' pages
/// alone, 4 rule 2 for the TaggedArenas' pages alone, 5 rule 1 unless main's GPU work wrote the
/// page back within the last second.
fn own_seq() -> u8 {
    static N: OnceLock<u8> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_OWN_SEQ").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The executor's work wrote page `p`'s 64 KiB in the walk's last flip or this one.
fn recent_exec_write(p: u64) -> bool {
    let a = p << 12;
    if !(SPAN_BASE..SPAN_END).contains(&a) {
        return false;
    }
    let f = exec_write_flips().get(((a - SPAN_BASE) >> 16) as usize).map_or(0, |x| x.load(Ordering::Relaxed)) as u64;
    f != 0 && WALK_FLIP.load(Ordering::Relaxed) <= f + 1
}

/// The pages of `spans` (page intervals) the CPU wrote by the write watch (looked at in windows
/// of a GiB, a few tries while one of main's takes is under way), copied into `copied` unless
/// there already; returned to the walk as guest memory's (`OWN_RETURNED`).
/// The engine's frame allocators (TaggedArena, Frame...), a bit an allocator id (`Front` sets it
/// at its syncs; read by the snapshot thread, `own_take`).
static FRAME_OWNERS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static FRAME_OWNERS_SET: AtomicBool = AtomicBool::new(false);
/// Own pages of the frame allocators taken for being unlike their last copy (`own_take`).
static SNAP_FRAME_PAGES: AtomicU64 = AtomicU64::new(0);

fn note_frame_owners(ids: &[u8]) {
    let mut w = [0u64; 4];
    for &i in ids {
        w[(i >> 6) as usize] |= 1 << (i & 63);
    }
    for (k, v) in w.iter().enumerate() {
        FRAME_OWNERS[k].store(*v, Ordering::Relaxed);
    }
    FRAME_OWNERS_SET.store(true, Ordering::Release);
}

/// The allocators whose own pages the snapshots check by content (`frame_owned`): the frame
/// allocators, and the bucket allocators (`DS_NATIVE_EXEC_CONTENT_BUCKETS=0` leaves them out):
/// the CPU writes small per-frame values into their pages beside data the executor's work wrote
/// (a counter of the light clusters' program and the HUD's values; a float the lighting's
/// composite reads, 163.9 on the native side against 135.4 in guest memory, run -224749).
fn content_checked(name: &str) -> bool {
    static BUCKETS: OnceLock<bool> = OnceLock::new();
    name.contains("TaggedArena") || name.contains("Frame") || (*BUCKETS.get_or_init(|| std::env::var("DS_NATIVE_EXEC_CONTENT_BUCKETS").ok().as_deref() != Some("0")) && name.contains("Bucket"))
}

/// The engine's TaggedArena allocators, a bit an allocator id (`tagged_owned`).
static TAGGED_OWNERS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static TAGGED_OWNERS_SET: AtomicBool = AtomicBool::new(false);

/// `addr` lies in memory of a TaggedArena allocator (the per-frame arenas whose memory the
/// executor's work and the CPU's constants take turns in).
fn tagged_owned(addr: u64) -> bool {
    if !TAGGED_OWNERS_SET.load(Ordering::Acquire) {
        let mut w = [0u64; 4];
        for a in crate::engine::allocators().into_iter().filter(|a| a.name.contains("TaggedArena")) {
            w[(a.id >> 6) as usize] |= 1 << (a.id & 63);
        }
        for (k, v) in w.iter().enumerate() {
            TAGGED_OWNERS[k].store(*v, Ordering::Relaxed);
        }
        TAGGED_OWNERS_SET.store(true, Ordering::Release);
    }
    let o = crate::engine::owner(addr);
    o != 0 && TAGGED_OWNERS[(o >> 6) as usize].load(Ordering::Relaxed) & (1 << (o & 63)) != 0
}

fn frame_owned(addr: u64) -> bool {
    if !FRAME_OWNERS_SET.load(Ordering::Acquire) {
        let ids: Vec<u8> = crate::engine::allocators().into_iter().filter(|a| content_checked(&a.name)).map(|a| a.id).collect();
        note_frame_owners(&ids);
    }
    let o = crate::engine::owner(addr);
    o != 0 && FRAME_OWNERS[(o >> 6) as usize].load(Ordering::Relaxed) & (1 << (o & 63)) != 0
}

/// `DS_NATIVE_EXEC_NO_TAKE=<hex base>+<hex size>` (diagnosis): own pages in that range are never
/// taken from guest memory by the snapshots (the executor's GPU results there stay as its work
/// left them), and the first takes skipped so are logged: whether main's written-back GPU data
/// reaches the executor's own structures there (the GI probes' storage, 2026-11-29).
fn no_take(p: u64) -> bool {
    static R: OnceLock<(u64, u64)> = OnceLock::new();
    let &(b, n) = R.get_or_init(|| {
        std::env::var("DS_NATIVE_EXEC_NO_TAKE").ok().and_then(|v| {
            let mut it = v.split('+').map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok());
            Some((it.next()??, it.next()??))
        }).unwrap_or((0, 0))
    });
    n != 0 && (p << 12) >= b && (p << 12) < b + n
}

static NO_TAKE_LOGGED: AtomicU64 = AtomicU64::new(0);
static NO_TAKE_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// An own page `no_take` keeps from a snapshot's take (`pass`: which one): counted, the first 60
/// logged.
fn no_take_skip(p: u64, pass: &str, k: usize) {
    NO_TAKE_SKIPPED.fetch_add(1, Ordering::Relaxed);
    if NO_TAKE_LOGGED.fetch_add(1, Ordering::Relaxed) < 60 {
        crate::info!("native exec: no-take: page {:#x} kept from snapshot {k}'s {pass} take ({} skipped so far)", p << 12, NO_TAKE_SKIPPED.load(Ordering::Relaxed));
    }
}

fn own_take(spans: &[(u64, u64)], copied: &mut HashMap<u64, std::sync::Arc<[u8]>>, k: usize) {
    let mut sorted = spans.to_vec();
    sorted.sort_unstable();
    let mut windows: Vec<(u64, u64)> = Vec::new();
    for &(a, b) in &sorted {
        match windows.last_mut() {
            Some(w) if a >> 18 == w.0 >> 18 => w.1 = w.1.max(b),
            _ => windows.push((a, b)),
        }
    }
    let inside = |p: u64| -> bool {
        let i = sorted.partition_point(|&(a, _)| a <= p);
        i > 0 && sorted[..i].iter().rev().take(64).any(|&(a, b)| a <= p && p < b)
    };
    let mut dirty: Vec<u64> = Vec::new();
    let mut back: Vec<u64> = Vec::new();
    for (w0, w1) in windows {
        let mut ok = false;
        for _ in 0..8 {
            dirty.clear();
            if super::ww::peek(w0, w1, &mut dirty) {
                ok = true;
                break;
            }
            std::thread::sleep(Duration::from_micros(250));
        }
        if !ok {
            SNAP_OWN_MISSED.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let mut last = OWN_LAST.lock();
        let last = last.get_or_insert_with(HashMap::new);
        for &p in &dirty {
            if inside(p) && !copied.contains_key(&p) && readable(p << 12, PAGE) {
                let h = page_hash(p << 12);
                if own_same(last, p, h) {
                    SNAP_OWN_SAME.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if no_take(p) {
                    no_take_skip(p, "marked", k);
                    continue;
                }
                if let Some(b) = copy_page(p) {
                    last.insert(p, (h, k as u32));
                    copied.insert(p, b);
                    back.push(p);
                }
            }
        }
    }
    // (Own pages of the frame allocators: taken when unlike their last copy, marks or not. The
    // frame allocators' memory is the CPU's again a few frames after the executor's work wrote
    // it, and the write watch's marks of the CPU's writes there were lost at times: the loading
    // screen's UI quads read their vertex and constant data from such pages, 23 of 25 of them
    // unlike guest memory at a check while the clouds were missing, run -234158.)
    {
        let mut last = OWN_LAST.lock();
        let last = last.get_or_insert_with(HashMap::new);
        let mut took = 0u64;
        for &(a, b) in &sorted {
            if b - a > 1024 || !frame_owned(a << 12) {
                continue;
            }
            for p in a..b {
                if copied.contains_key(&p) || !readable(p << 12, PAGE) {
                    continue;
                }
                let h = page_hash(p << 12);
                if own_same(last, p, h) {
                    continue;
                }
                if no_take(p) {
                    no_take_skip(p, "frame allocators'", k);
                    continue;
                }
                if let Some(bp) = copy_page(p) {
                    last.insert(p, (h, k as u32));
                    copied.insert(p, bp);
                    back.push(p);
                    took += 1;
                }
            }
        }
        SNAP_FRAME_PAGES.fetch_add(took, Ordering::Relaxed);
    }
    if !back.is_empty() {
        SNAP_OWN_PAGES.fetch_add(back.len() as u64, Ordering::Relaxed);
        OWN_RETURNED.lock().extend(back);
    }
}

/// Own pages the CPU wrote that the submission writes again (`Snap::own_force`): copied into
/// `copied` unless there already or unchanged since their last copy (`OWN_LAST`). Not returned to
/// the walk: the submission's work writes them, they stay the executor's.
fn own_force_take(pages: &[u64], copied: &mut HashMap<u64, std::sync::Arc<[u8]>>, k: usize) {
    let mut last = OWN_LAST.lock();
    let last = last.get_or_insert_with(HashMap::new);
    let (mut took, mut same) = (0u64, 0u64);
    for &p in pages {
        if copied.contains_key(&p) || !readable(p << 12, PAGE) {
            continue;
        }
        let h = page_hash(p << 12);
        // (The submission's work writes these again: unchanged since their last copy, they are not
        // taken again even though the executor's work wrote them since (`own_same` would take
        // ~13 M pages a gate run instead of ~0.5 M, the load's buckets most of them, and the
        // executor fell ~300 flips behind, run -025739).)
        if last.get(&p).is_some_and(|&(h0, _)| h0 == h) {
            same += 1;
            continue;
        }
        if no_take(p) {
            no_take_skip(p, "forced", k);
            continue;
        }
        if let Some(b) = copy_page(p) {
            last.insert(p, (h, k as u32));
            copied.insert(p, b);
            took += 1;
        }
    }
    SNAP_FORCE_PAGES.fetch_add(took, Ordering::Relaxed);
    SNAP_FORCE_SAME.fetch_add(same, Ordering::Relaxed);
}
/// Pages this frame's work wrote that the work after a snapshot reads (`Snap::own_merge`): those
/// of the frame allocators, and others the write watch marks written by the CPU, copied with the
/// byte ranges to keep of the executor's (`Snap::merged`).
fn own_merge_take(list: &[(u64, Vec<(u32, u32)>)], copied: &HashMap<u64, std::sync::Arc<[u8]>>, merged: &mut Vec<(u64, std::sync::Arc<[u8]>, Vec<(u32, u32)>)>) {
    let mut took = 0u64;
    for (p, keep) in list {
        let p = *p;
        if copied.contains_key(&p) || !readable(p << 12, PAGE) {
            continue;
        }
        let want = frame_owned(p << 12) || {
            let mut d = Vec::new();
            super::ww::peek(p, p + 1, &mut d) && !d.is_empty()
        };
        if !want {
            continue;
        }
        if no_take(p) {
            no_take_skip(p, "merged", 0);
            continue;
        }
        if let Some(b) = copy_page(p) {
            merged.push((p, b, keep.clone()));
            took += 1;
        }
    }
    SNAP_MERGE_PAGES.fetch_add(took, Ordering::Relaxed);
}
static SNAP_MERGE_PAGES: AtomicU64 = AtomicU64::new(0);
static SNAP_FORCE_PAGES: AtomicU64 = AtomicU64::new(0);
static SNAP_FORCE_SAME: AtomicU64 = AtomicU64::new(0);
static FORCE_LOOKS_FAILED: AtomicU64 = AtomicU64::new(0);
/// Pages handed so to earlier snapshots not yet taken (`Front::own_writes_to_snap`).
static FORCE_EARLIER: AtomicU64 = AtomicU64::new(0);

/// Every frame drawn: the largest range a submission's start snapshot takes (the CPU's per-frame
/// allocations; whole vertex buffers stay the walk's; `DS_NATIVE_EXEC_SUB_SNAP_MAX_KIB`), and
/// the switch (`DS_NATIVE_EXEC_SUB_SNAPS=0` off).
fn sub_snap_range_max() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SUB_SNAP_MAX_KIB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(1 << 20, |k| k << 10))
}

/// `DS_NATIVE_EXEC_GATE_MET=1` (every frame drawn): waits met at the walk wait for main's start
/// of their submission too (`Front::effect`).
fn gate_met() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| continuous() && sub_snaps() && std::env::var("DS_NATIVE_EXEC_GATE_MET").ok().as_deref() == Some("1"))
}

fn sub_snaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SUB_SNAPS").ok().as_deref() != Some("0"))
}

/// Whether snapshot `s`'s submission has been begun by main's command processor (or it has none).
fn cp_started(s: &Snap) -> bool {
    s.cp.is_none_or(|(q, i)| crate::gpu::queue_counts(q).is_none_or(|c| c.1 >= i))
}

/// Whether snapshot `s`'s moment has come: its submission begun by main, and its label met now.
fn snap_met_now(s: &Snap) -> bool {
    cp_started(s) && (!s.label || guest_value(s.addr, s.wide).is_some_and(|v| compare(s.func, v & s.mask, s.reference & s.mask)))
}

/// Drift checks taken at pictures gone wrong (`DS_NATIVE_EXEC_DRIFT_ON_BAD`; kept apart from the
/// walk's statistics, which each check's report starts afresh).
static ONSET_CHECKS: AtomicU64 = AtomicU64::new(0);

static SNAPS: parking_lot::Mutex<BTreeMap<usize, Snap>> = parking_lot::Mutex::new(BTreeMap::new());
/// Every frame drawn: the submissions' start snapshots by main's queue and index, for main's
/// command processor to take each the moment it begins that submission (`cp_begins`).
static CP_SNAPS: parking_lot::Mutex<BTreeMap<(u32, u64), usize>> = parking_lot::Mutex::new(BTreeMap::new());
/// Submission start snapshots taken (or waited for) on main's command processor's thread
/// (`cp_begins`): how many, and the time it spent on them.
static CP_TAKEN: AtomicU64 = AtomicU64::new(0);
static CP_TAKEN_NS: AtomicU64 = AtomicU64::new(0);
/// Of them: the time waiting for a copy another thread had begun, and the copies made here
/// (their number and the pages their spans hold).
static CP_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static CP_COPIES: AtomicU64 = AtomicU64::new(0);
static CP_COPY_PAGES: AtomicU64 = AtomicU64::new(0);

/// `DS_NATIVE_EXEC_CP_TAKE=0`: the submissions' start snapshots left to the watcher and the
/// executor, as before 2026-11-29 (`cp_begins`).
fn cp_take_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| continuous() && sub_snaps() && std::env::var("DS_NATIVE_EXEC_CP_TAKE").ok().as_deref() != Some("0"))
}

/// Every frame drawn: main's command processor begins submission `index` of queue `queue` (as it
/// takes it from the queue, `gpu::run_queue`): that submission's start snapshot is taken here, on
/// main's thread, unless it is taken already; one being taken is waited for. Taken later (by the
/// executor arriving at its mark while the watcher was busy), the title had at times reused the
/// memory by then: a dispatch's descriptor table read as zeros, the exposure program ran with
/// nothing bound, and the next frame's scene came out black (run -090222: flips 1585, 1607 and
/// 1609 before the black 1586, 1608 and 1610 at the title).
pub fn cp_begins(queue: u32, index: u64) {
    if !cp_take_on() {
        return;
    }
    let k = {
        let mut m = CP_SNAPS.lock();
        if m.is_empty() {
            return;
        }
        // (This queue's older entries: their submissions are begun already.)
        let stale: Vec<(u32, u64)> = m.range((queue, 0)..(queue, index)).map(|(key, _)| *key).collect();
        for key in stale {
            m.remove(&key);
        }
        match m.remove(&(queue, index)) {
            Some(k) => k,
            None => return,
        }
    };
    let t0 = Instant::now();
    let spans = {
        let mut g = SNAPS.lock();
        let Some(sn) = g.get_mut(&k) else { return };
        if sn.done {
            return;
        }
        if sn.taking {
            None
        } else {
            sn.taking = true;
            Some(sn.spans.clone())
        }
    };
    match spans {
        Some(spans) => {
            CP_COPIES.fetch_add(1, Ordering::Relaxed);
            CP_COPY_PAGES.fetch_add(spans.iter().map(|&(a, b)| b - a).sum::<u64>(), Ordering::Relaxed);
            snap_copy(k, spans, &mut VecDeque::new(), false);
        }
        None => {
            // (Being copied by the watcher or the executor: main goes on once it is done.)
            while t0.elapsed() < Duration::from_millis(250) {
                if SNAPS.lock().get(&k).is_none_or(|s| s.done) {
                    break;
                }
                std::thread::sleep(Duration::from_micros(50));
            }
            CP_WAIT_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    CP_TAKEN.fetch_add(1, Ordering::Relaxed);
    CP_TAKEN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}
/// Snapshots taken late (`watch`).
static SNAP_LATE: AtomicU64 = AtomicU64::new(0);
/// The next snapshot's id.
static SNAP_NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Every frame drawn: at most this many snapshots kept (the oldest dropped: an executor that
/// stopped taking them). ~205 a flip at the intro, ~7 KB each on average; at 4,096 an executor
/// ~20 flips behind (checks every 600) missed 6% of them.
const SNAPS_MAX: usize = 16384;
/// Every frame drawn: how long the executor waits at a wait's snapshot for its copy (the
/// label not yet set in guest memory) before going on without it (the work after the wait then
/// reads what the mirror holds). At 100 ms, with the executor ~50 flips a second close behind
/// the title, a stall of the title's of ~285 ms before it set a label left the title screen's
/// logo out of one native picture (flip 3003 of run -142442); main's command processor and the
/// title wait for that label as long as it takes.
const SNAP_WAIT: Duration = Duration::from_secs(1);
/// How long the executor waits at a mark for a snapshot the snapshot thread is copying.
const SNAP_TAKING_MAX: Duration = Duration::from_secs(2);

/// `DS_NATIVE_EXEC_SNAPS_EVERY=0`: no wait snapshots while every frame is drawn (they are taken
/// in held frames only, as until 2026-11-28).
fn snaps_every() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SNAPS_EVERY").ok().as_deref() != Some("0"))
}

/// The record words `loads` names (record index, guest address, words) taken from snapshot
/// `si` where it holds them: the words changed.
fn snap_patch_rec(g: &BTreeMap<usize, Snap>, si: usize, rec: &mut RecRef, loads: &[(u32, u64, u32)]) -> u64 {
    let Some(s) = g.get(&si).filter(|s| s.done) else { return 0 };
    let mut words = 0;
    for &(at, a, n) in loads {
        // (A page looked up once for the words of the run on it.)
        let mut k = 0u64;
        while k < n as u64 {
            let x = a + 4 * k;
            let on_page = ((PAGE - (x & (PAGE - 1))) / 4).max(1).min(n as u64 - k);
            if let Some(page) = s.copied.get(&(x >> 12)) {
                for j in 0..on_page {
                    let o = ((x + 4 * j) & (PAGE - 1)) as usize;
                    if o + 4 > page.len() {
                        continue;
                    }
                    let v = u32::from_le_bytes([page[o], page[o + 1], page[o + 2], page[o + 3]]);
                    let i = (at as u64 + k + j) as usize;
                    if rec.words().get(i).is_some_and(|&d| d != v) {
                        rec.words_mut()[i] = v;
                        words += 1;
                    }
                }
            }
            k += on_page;
        }
    }
    words
}

/// The bytes of `items` (guest address, bytes) on pages snapshot `s` holds taken from it: the
/// bytes patched.
fn snap_patch_items(s: &Snap, items: &mut [(u64, Vec<u8>)]) -> u64 {
    let mut patched = 0;
    for (a, v) in items.iter_mut() {
        let (a0, n) = (*a, v.len() as u64);
        let mut p = a0 >> 12;
        while p << 12 < a0 + n {
            if let Some(page) = s.copied.get(&p) {
                let (s0, s1) = ((p << 12).max(a0), ((p + 1) << 12).min(a0 + n));
                let (from, to) = ((s0 - (p << 12)) as usize, (s0 - a0) as usize);
                let len = (s1 - s0) as usize;
                v[to..to + len].copy_from_slice(&page[from..from + len]);
                patched += len as u64;
            }
            p += 1;
        }
    }
    patched
}
static WATCHER: OnceLock<()> = OnceLock::new();

fn copy_page(p: u64) -> Option<std::sync::Arc<[u8]>> {
    let a = p << 12;
    readable(a, PAGE).then(|| {
        let mut v = vec![0u8; PAGE as usize];
        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, v.as_mut_ptr(), PAGE as usize) };
        std::sync::Arc::from(v.into_boxed_slice())
    })
}

/// The snapshots' watcher: polls the waited-for labels and copies what the work after each
/// reads the moment it is set. The labels are polled between every `POLL_PAGES` pages copied
/// too: copying a snapshot's ranges (up to 64 MiB) took long enough for a frame counter to pass
/// the value an equality wait wanted unseen, and the executor stalled at its mark (the title's
/// logo and menu, 2026-11-28).
fn watch() {
    let mut todo: VecDeque<(usize, Vec<(u64, u64)>)> = VecDeque::new();
    loop {
        let pending = snap_poll(&mut todo);
        // (The copies outside the lock: the walk and the executor go on meanwhile. Intervals
        // a held frame's walk adds while one is under way are copied after it.)
        while let Some((k, spans)) = todo.pop_front() {
            snap_copy(k, spans, &mut todo, true);
        }
        // (A precise short sleep while some are pending: `thread::sleep`'s 20 us was ~1 ms.)
        if pending {
            crate::thread::short_sleep(Duration::from_micros(50));
        } else {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

/// Copies snapshot `k`'s pages (`spans`, and those the walk adds meanwhile) and marks it done;
/// `poll`: the labels polled between every `POLL_PAGES` pages (the watcher), new ones queued
/// in `todo`.
/// Alone mode: snapshot pages left as the walk read them by the write watch's word (`snap_copy`).
static SNAP_PAGES_WW: AtomicU64 = AtomicU64::new(0);

fn snap_copy(k: usize, mut spans: Vec<(u64, u64)>, todo: &mut VecDeque<(usize, Vec<(u64, u64)>)>, poll: bool) {
    let mut copied: HashMap<u64, std::sync::Arc<[u8]>> = HashMap::new();
    let (mut hashes, mut own, mut force, mut merge_list): (Vec<std::sync::Arc<Vec<u64>>>, Vec<(u64, u64)>, Vec<u64>, Vec<(u64, Vec<(u32, u32)>)>) = SNAPS.lock().get(&k).map(|s| (s.walk_hash.clone(), s.own_spans.clone(), s.own_force.clone(), s.own_merge.clone())).unwrap_or_default();
    let ww_epoch = SNAPS.lock().get(&k).map_or(0, |s| s.ww_epoch);
    let mut own_done = 0;
    let mut force_done = 0;
    let mut merge_done = 0;
    let mut merged: Vec<(u64, std::sync::Arc<[u8]>, Vec<(u32, u32)>)> = Vec::new();
    let mut n = 0;
    let mut since = 0usize;
    let (mut same, mut took) = (0u64, 0u64);
    let mut ww_same = 0u64;
    loop {
        for (si, &(p0, p1)) in spans.iter().enumerate().skip(n) {
            let hv = hashes.get(si).cloned();
            // (Alone mode: the walk takes the write watch's marks of the ranges it reads, so a page
            // it hashed and the write watch has not marked since is as the walk read it, not read
            // again: the executor hashed every page of every wait's spans, ~37,000 a flip, 95% of
            // them found unchanged, ~390 ms a gameplay flip, run -124307.)
            let mut marked: Vec<u64> = Vec::new();
            let by_ww = alone() && super::ww::peek_since(p0, p1, ww_epoch, &mut marked);
            // (The marks walked in step with the pages: `marked` is sorted. A page passed over here
            // took a map lookup and a search each, ~37,000 pages a flip, most of them unchanged.)
            let mut mi = 0usize;
            for p in p0..p1 {
                let wh = hv.as_ref().and_then(|h| h.get((p - p0) as usize)).copied().unwrap_or(0);
                if by_ww && wh != 0 {
                    while mi < marked.len() && marked[mi] < p {
                        mi += 1;
                    }
                    if mi >= marked.len() || marked[mi] != p {
                        same += 1;
                        ww_same += 1;
                        since += 1;
                        if poll && since >= POLL_PAGES {
                            since = 0;
                            snap_poll(todo);
                        }
                        continue;
                    }
                }
                if !copied.contains_key(&p) {
                    // (As the walk knew it: not copied.)
                    if wh != 0 && readable(p << 12, PAGE) && page_hash(p << 12) == wh {
                        same += 1;
                    } else if let Some(b) = copy_page(p) {
                        copied.insert(p, b);
                        took += 1;
                    }
                }
                since += 1;
                if poll && since >= POLL_PAGES {
                    since = 0;
                    snap_poll(todo);
                }
            }
        }
        n = spans.len();
        if own.len() > own_done {
            own_take(&own[own_done..], &mut copied, k);
            own_done = own.len();
        }
        if force.len() > force_done {
            own_force_take(&force[force_done..], &mut copied, k);
            force_done = force.len();
        }
        if merge_list.len() > merge_done {
            own_merge_take(&merge_list[merge_done..], &copied, &mut merged);
            merge_done = merge_list.len();
        }
        let mut g = SNAPS.lock();
        let Some(s) = g.get_mut(&k) else { break };
        if s.spans.len() > n || s.own_spans.len() > own_done || s.own_force.len() > force_done || s.own_merge.len() > merge_done {
            spans = s.spans.clone();
            hashes = s.walk_hash.clone();
            own = s.own_spans.clone();
            force = s.own_force.clone();
            merge_list = s.own_merge.clone();
            continue;
        }
        s.merged.append(&mut merged);
        s.copied.extend(copied.drain());
        s.taking = false;
        s.done = true;
        break;
    }
    SNAP_PAGES_SAME.fetch_add(same, Ordering::Relaxed);
    SNAP_PAGES_COPIED.fetch_add(took, Ordering::Relaxed);
    SNAP_PAGES_WW.fetch_add(ww_same, Ordering::Relaxed);
}

/// Guest memory for the work a wait's snapshot governs, read again when it runs
/// (`Run::redo_tsharps`): the snapshot's copy of a page it copied, else guest memory now.
struct SnapMem<'a> {
    snap: Option<&'a Snap>,
}

impl SnapMem<'_> {
    /// Eight dwords (a T#) at `a` as the work reads them: from the snapshot's copy of a page it
    /// copied (changed between the walk and the wait's label); None else, the walk's T# standing.
    /// (Guest memory when the work runs is no T#'s source: the title reuses the memory of its
    /// descriptors by then, and T#s read from it named images of garbage sizes, ~10 GiB of them
    /// made in seconds and the executor's device out of memory, run -171942.)
    fn tsharp(&mut self, a: u64) -> Option<[u32; 8]> {
        let s = self.snap?;
        let o = (a & (PAGE - 1)) as usize;
        let pg = s.copied.get(&(a >> 12))?;
        if o + 32 > pg.len() {
            return None;
        }
        let mut t = [0u32; 8];
        for (k, w) in t.iter_mut().enumerate() {
            let j = o + 4 * k;
            *w = u32::from_le_bytes([pg[j], pg[j + 1], pg[j + 2], pg[j + 3]]);
        }
        Some(t)
    }
}

impl ::native::record::Memory for SnapMem<'_> {
    fn read_site(&mut self, addr: u64, out: &mut [u32], site: u8) -> bool {
        if ::native::exec::clear_reads_on() {
            if let Some(p) = ::native::exec::clear_hit(addr, 4 * out.len() as u64) {
                super::shadow::clear_read_note(addr, out.len(), site | 16, p);
            }
        }
        self.read(addr, out)
    }

    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        clear_watch_read(addr, 4 * out.len() as u64);
        if let Some(s) = self.snap {
            let o = (addr & (PAGE - 1)) as usize;
            let n = 4 * out.len();
            if o + n <= PAGE as usize {
                if let Some(pg) = s.copied.get(&(addr >> 12)) {
                    if pg.len() >= o + n {
                        for (k, w) in out.iter_mut().enumerate() {
                            let j = o + 4 * k;
                            *w = u32::from_le_bytes([pg[j], pg[j + 1], pg[j + 2], pg[j + 3]]);
                        }
                        return true;
                    }
                }
            }
        }
        ::native::record::Memory::read(&mut super::shadow::Guest, addr, out)
    }
}

/// Snapshot pages found as the walk knew them (not copied), and those copied.
static SNAP_PAGES_SAME: AtomicU64 = AtomicU64::new(0);
static SNAP_PAGES_COPIED: AtomicU64 = AtomicU64::new(0);

/// Pages the watcher copies between two polls of the labels (~1 MiB).
const POLL_PAGES: usize = 256;

/// One poll of the pending snapshots' labels: those met now (or late, below) marked as being
/// taken and queued in `todo`. False when none is pending.
fn snap_poll(todo: &mut VecDeque<(usize, Vec<(u64, u64)>)>) -> bool {
    let mut pending = false;
    let mut g = SNAPS.lock();
    for (k, s) in g.iter_mut().filter(|(_, s)| !s.done && !s.taking) {
        pending = true;
        // (Alone mode: a submission's start snapshot is the executor's, at its mark.)
        if alone() && !s.label {
            continue;
        }
        // (A submission's start: not before main's command processor has begun it. Waits' labels
        // gated so too made the title and the menu glitch for two flips at a time, eight pairs
        // off by up to 61/255 where none had been, run -183439: their moment stays the label's.)
        if !cp_started(s) {
            continue;
        }
        if !s.label {
            s.taking = true;
            todo.push_back((*k, s.spans.clone()));
            continue;
        }
        let cur = guest_value(s.addr, s.wide);
        let now = cur.is_some_and(|v| compare(s.func, v & s.mask, s.reference & s.mask));
        // (An equality wait on a counter the title's CPU counts: below the value at the walk, a
        // little past it now. A frame counter waited for at 0xedf and seen at 0xee1 stalled the
        // executor 1 s at the main menu; main's history holds no CPU writes.)
        // (Equal to the value at the walk and past it now counts too: a frame counter at 0x11a1
        // for a wait on 0x11a1 was 0x11a3 when the watcher looked. Not a flag equal to the
        // value at the walk and reset since: one still set from its last use is set again once
        // this use's blocks are written; taken then, the logo's light rays came out blocky from
        // the first native picture, run -150614.)
        let crossed = s.func == 3 && match (s.walk_value, cur) {
            (Some(w), Some(v)) => {
                let (w, v, r) = (w & s.mask, v & s.mask, s.reference & s.mask);
                w <= r && v > r && v - r < 64
            }
            _ => false,
        };
        // (Late: the label met the wait between two looks and moved on, as main's command
        // processors saw it; an equality wait's counter passed. A label equal to 1 for a moment,
        // then 0x212, stalled the executor at the title's logo, 2026-11-28.)
        let late = !now && (crossed || (!super::own() && s.created.elapsed() > Duration::from_millis(1) && crate::gpu::cp::label_met_since(s.addr, s.wide, s.func, s.mask, s.reference, s.created)));
        if now || late {
            if late {
                SNAP_LATE.fetch_add(1, Ordering::Relaxed);
                s.late = true;
            }
            s.taking = true;
            todo.push_back((*k, s.spans.clone()));
        }
    }
    pending
}

/// A wait guest memory decides (a flag the title's CPU sets, no producer
/// the executor runs) passes only once the other queues that can run have
/// run the work walked before it (`DS_NATIVE_EXEC_WALK_ORDER=0` off): the
/// CPU sets such a flag after main's GPU, not the executor, is past that
/// work (a copy kernel waiting on one overwrote a view's constant block
/// before the executor's draws that read it had run).
fn walk_order_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_WALK_ORDER").ok().as_deref() != Some("0"))
}


/// `DS_NATIVE_EXEC_GUARD_READ=1`: indirect commands' records also read back
/// to the CPU and judged there, with their lines (a GPU wait each). The guard
/// pass on the executor's GPU (`Exec::guard_args`) zeroes such records either
/// way; a traced program's dispatches are read back regardless.
fn guard_read() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_GUARD_READ").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_EXEC_INDIRECT_LOG=<executor flip>` (diagnosis): that flip's indirect draws, a line
/// each (400 at most): their records' address, count, stride, count word and indices, the
/// rendering instance's targets, and whether the draw writes memory: how the guard passes could
/// be joined.
/// `DS_NATIVE_EXEC_GPU_PROFILE=<executor flip>` (diagnosis): that flip's work timed on the GPU,
/// a timestamp after every command (`Exec::gprof_begin`), reported by kind and program
/// (`DS_NATIVE_GPROF_SEGMENTS=1`: only after the barriers and the like, each segment's time on
/// the mark that ends it, `native::exec::GProf`).
/// Small direct dispatches of a program in a row before it is made batched (main's `BATCH_STREAK`).
const STREAK_BATCH: u32 = 4;

/// `DS_NATIVE_EXEC_RUNS=0`: no dispatch joins a run (`Exec::dispatch`), as before 2026-11-30.
fn runs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_RUNS").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_EXEC_RUNS_ONLY=<hash>+<hash>` / `DS_NATIVE_EXEC_RUNS_SKIP=<hash>+<hash>` (diagnosis):
/// only those programs' dispatches join runs, or all but those.
fn runs_for(hash: u64) -> bool {
    static L: OnceLock<(Vec<u64>, Vec<u64>)> = OnceLock::new();
    let (only, skip) = L.get_or_init(|| {
        let parse = |v: &str| std::env::var(v).unwrap_or_default().split(['+', ',']).filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect::<Vec<u64>>();
        (parse("DS_NATIVE_EXEC_RUNS_ONLY"), parse("DS_NATIVE_EXEC_RUNS_SKIP"))
    });
    (only.is_empty() || only.contains(&hash)) && !skip.contains(&hash)
}

/// `DS_NATIVE_GPROF_FLIPS=<n>` (diagnosis): the GPU profile spans n executor flips from the one
/// asked for (default 1), each flip's start among its syncs (`flip`): how one flip's work meets
/// the next's on the GPU.
fn gprof_flips() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_GPROF_FLIPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 8))
}

fn gpu_profile_flip() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    let n = *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_GPU_PROFILE").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    if n != 0 {
        n
    } else {
        GPROF_AT.load(Ordering::Relaxed)
    }
}

fn indirect_log_flip() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_INDIRECT_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn check_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_CHECK").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(60))
}

/// `DS_NATIVE_EXEC_HOLD_CHECKS=0` (every frame drawn): the holds sync only, no check of the
/// frame after each; the native pictures start after the warm-up sync, 30 flips after the first.
/// The checks held the title ~4-5 s each: with the first two at the title's logo, the window the
/// user watched froze there. (Without the warm-up sync too, the logo's pictures were wrong for
/// ~400 flips in two runs of three: the pages the executor's first frames write, ~32,000, and
/// the effects that read the frame before, not seeded from main's.)
fn hold_checks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !(continuous() && std::env::var("DS_NATIVE_EXEC_HOLD_CHECKS").ok().as_deref() == Some("0")))
}

/// `DS_NATIVE_PRESENT_SAMPLES=1` (diagnosis): the first six shared pictures and every 600th read
/// back and logged. Each read back waits for all the executor's work: ~200 ms a picture, six
/// slow flips at the logo and one every ~12 s the user saw as stutters.
fn present_samples() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PRESENT_SAMPLES").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_EXEC_CHECK_FROM=<flip>`: no sync or check before that flip
/// (a tour's title presses then meet no holds: with them the game ran about
/// a second in every four and a 4-second press to skip the opening could
/// miss).
fn check_from() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_CHECK_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The span the executor mirrors: main's GPU span (0x10_0000_0000 to 0x18_0000_0000) and as
/// much again above it. Its mirror is sparse (only pages its work touches are bound): in 4-2 a
/// compute program's buffers lay above main's span and its work was left out.
/// From 0x8_0000_0000 too (2026-11-28): at the gate a program bound a 32-byte buffer at
/// 0x8_026e_e880, below main's span; left out every time it ran, its outputs were never the
/// executor's and ~410 programs read them, ~3,200 draws a gameplay frame left out (run -165725).
pub(super) const SPAN_BASE: u64 = 0x8_0000_0000;
pub(super) const SPAN_END: u64 = 0x20_0000_0000;
const PAGE: u64 = 4096;
/// A bound range larger than this is taken at this size by the memory rule
/// (counted), in the compared frame `EXACT_CAP`.
const RANGE_CAP: u64 = 64 << 20;
const EXACT_CAP: u64 = 512 << 20;
/// Upload bytes the executor may have queued before the title's
/// submissions wait for it.
const QUEUED_MAX: u64 = 1 << 30;
/// The upload bytes queued for the executor before the title waits, every
/// frame drawn (its uploads are its own memory beside the game's).
const QUEUED_MAX_CONTINUOUS: u64 = 256 << 20;

fn queued_max() -> u64 {
    if continuous() {
        QUEUED_MAX_CONTINUOUS
    } else {
        QUEUED_MAX
    }
}
/// A wait blocked this long while nothing else runs passes if guest memory
/// satisfies it (counted).
const FORCE_AFTER: Duration = Duration::from_secs(2);
/// Every frame drawn (`DS_NATIVE_EXEC_CONTINUOUS=1`): how long the title waits for
/// a behind executor before a submission is dropped (dropping one leaves its
/// later work reading what it never wrote: the culling pass's draw records
/// came out as garbage, 16 draws left out by the guard).
const THROTTLE_AFTER: Duration = Duration::from_secs(120);
/// Every frame drawn: the ops the executor's queues may hold before it takes
/// no more from the title (whose sends then wait). With ~2.1 M ops queued the
/// PC ran short of memory (Windows compressing memory at 100-200% CPU, the
/// system's shadow copies dropped "low on virtual memory").
const MAX_QUEUED_OPS: usize = 50_000;
/// Every frame drawn: under this much available physical memory (MiB), or
/// under `LOW_COMMIT_MIB` of available commit, the executor drops what it
/// holds and sits out frames (`EXEC_PAUSED`), the title drawing on alone,
/// until there is `RESUME_MEMORY_MIB` and `RESUME_COMMIT_MIB` again for
/// `RESUME_AFTER`; it rejoins at a sync. Its backlog of ~606,000 ops once
/// grew the committed memory until the desktop stopped responding; the game
/// alone leaves ~3 GB of a 32 GB PC free at the gate and ~1 GB loading.
/// (Commit 6 and 8 GB since 2026-11-28 evening: at 10 GB the executor sat out the gate's
/// gameplay from its first frame with the user's programs open, ~10.1 GB available, the PC's
/// physical memory ~3.5 GB free, run -170159.)
const LOW_MEMORY_MIB: u64 = 2048;
const LOW_COMMIT_MIB: u64 = 6144;
const RESUME_MEMORY_MIB: u64 = 3072;
const RESUME_COMMIT_MIB: u64 = 8192;
/// `DS_NATIVE_EXEC_LOW_MEMORY_MIB=<n>` (diagnosis, a PC with nothing else open): the physical
/// memory under which the executor sits out frames, `LOW_MEMORY_MIB` else (resuming 1 GiB above
/// it). The game alone left ~1.2-2 GB of the 32 GB PC free in the gate's gameplay with nothing else
/// open, and the executor sat out from the flip its drift check was due, run -213837.
fn low_memory_mib() -> (u64, u64) {
    static N: OnceLock<u64> = OnceLock::new();
    let low = *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_LOW_MEMORY_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(LOW_MEMORY_MIB));
    (low, if low == LOW_MEMORY_MIB { RESUME_MEMORY_MIB } else { low + 1024 })
}
const RESUME_AFTER: Duration = Duration::from_secs(10);
/// Set when the executor stopped for good: the title sends nothing more.
static EXEC_STOP: AtomicBool = AtomicBool::new(false);
/// Every frame drawn: set by the memory thread while video memory is above 90% of the budget or
/// physical memory under `PRESSURE_MEMORY_MIB`: the executor gives back textures unused for 30
/// flips every 30 (300 and 120 else), before it would sit out frames. At the gate with the user's
/// programs open it sat out after ~50-150 gameplay flips (video memory 22.0 of 22.8 GB, ~2 GB of
/// physical memory free, the executor's images ~6 GiB), run -173102.
static MEM_PRESSURE: AtomicBool = AtomicBool::new(false);
/// Its video memory's part (the process above `pressure_vram_pct` of its budget): with native
/// textures only that gives textures back early (`super::tex`). Textures are video memory, and
/// each one given back is detiled again on the executor's thread at its next use: under the
/// system memory's pressure alone, ~4 GB free on this PC most of the time, the turn at 1-1's load
/// made 2,474 textures anew (8.6 GB, ~0.8 s of the executor's thread, run -210505).
static VRAM_PRESSURE: AtomicBool = AtomicBool::new(false);
/// The process's video memory under `room_vram_pct` of its budget (the memory thread's): the
/// executor's images kept however long unused (`Run`'s eviction rounds).
static VRAM_ROOMY: AtomicBool = AtomicBool::new(false);
const PRESSURE_MEMORY_MIB: u64 = 4096;

/// Set while the every-frame executor sits out frames for memory.
static EXEC_PAUSED: AtomicBool = AtomicBool::new(false);
/// Every frame drawn: the flips the executor has run or dropped (`Front::flip` bounds the
/// title's lead on it to `LAG_FLIPS`).
static EXEC_FLIPS_DONE: AtomicU64 = AtomicU64::new(0);
/// Every frame drawn: how many flips the title may run ahead of the executor before it waits at
/// a flip (at most `LAG_WAIT_MAX` a flip, not while the executor's queued work waits for the
/// title's). Unbounded, the title ran seconds ahead at the main menu: the wait snapshots of
/// thousands of frames outgrew `SNAPS_MAX` (562,000 dropped, pictures 15/255 off) and the window
/// showed the game seconds late. At 3 the window showed each picture 4 flips after main showed
/// the same flip, at 2 three, at the same ~30 flips a second (runs -135212, -135637).
const LAG_FLIPS: u64 = 2;

/// `LAG_FLIPS`, or `DS_NATIVE_EXEC_LAG=<n>` (diagnosis: the window's lag against the title's pace).
fn lag_flips() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(LAG_FLIPS).max(1))
}
const LAG_WAIT_MAX: Duration = Duration::from_secs(1);

/// Every frame drawn: how many frames of the executor's work its GPU may have queued before its
/// thread waits at a flip for the oldest to be done.
const FRAMES_IN_FLIGHT: usize = 2;

/// The executor's ops by kind, for its time by kind (`Run::report_time`).
const OP_KINDS: [&str; 16] = ["uploads", "dispatches", "CP writes", "waits", "fills", "fast clears", "image fills", "snapshot marks", "copies", "flips", "views", "barriers", "draws", "ends", "mirror releases", "guest effects"];

/// `DS_NATIVE_ALONE=1`: alone mode (NATIVE-DESIGN.md 7j). The executor is the GPU: `gpu::submit`
/// gives main's queues nothing, the executor draws from the first frame with no syncs or checks,
/// and makes the command processor's effects in guest memory (labels, timestamps, interrupts,
/// flips) once its GPU has passed the work before them (`Run::guest`).
pub fn alone() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE").ok().as_deref() == Some("1"))
}

/// Alone mode: the title's unfenced reads of GPU results (`cullread`'s cull counts and view masks)
/// wait for the submissions that write them (`alone_wait_writes`), as main's reads wait for its
/// executor: per queue the submissions the walk ended (`ALONE_WALKED`), the writers among the ranges
/// written back (`ALONE_WRITERS`, `note_writers`), and the submissions whose work and write-backs
/// are done (`ALONE_DONE`, set by the guest thread).
static ALONE_WALKED: parking_lot::Mutex<BTreeMap<u32, u64>> = parking_lot::Mutex::new(BTreeMap::new());
/// Each 64 KiB block's writers not yet done: (start, end, queue, its submission's number), exact
/// ranges. (A block's latest writer stood for every byte of it until 2026-11-29: the title's read
/// of its readback slot, 144 bytes the CP's copies fill, waited ~120 ms each frame for the
/// submission it had just made, which wrote elsewhere in the block, run -192238.)
static ALONE_WRITERS: parking_lot::Mutex<Option<HashMap<u64, Vec<(u64, u64, u32, u64)>>>> = parking_lot::Mutex::new(None);
/// The 64 KiB blocks the title's reads of GPU results have looked at: only their writers are noted
/// (`note_writers`); a read of a block not looked at before waits for everything walked so far.
static ALONE_WATCHED: parking_lot::Mutex<std::collections::BTreeSet<u64>> = parking_lot::Mutex::new(std::collections::BTreeSet::new());
static ALONE_ANY_WATCHED: AtomicBool = AtomicBool::new(false);
static ALONE_DONE: parking_lot::Mutex<BTreeMap<u32, u64>> = parking_lot::Mutex::new(BTreeMap::new());
/// Alone mode's reads that waited, their time (us) and those that reached the limit.
static ALONE_READ_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Alone mode: a dispatch's ranges written back (`Disp::wb`): those of `WB_RANGE_MAX` or less, and
/// the part of any other over the title's cull counts (`cullread::array_range`, 300 KB); their
/// blocks' writer noted for the title's reads.
fn alone_wb(wranges: &[(u64, u64)], queue: u32) -> Vec<(u64, u64)> {
    let out = wb_filter(wranges);
    if out.is_empty() {
        return out;
    }
    // (`DS_NATIVE_ALONE_WB_WATCH=<hex address>`, diagnosis: the written ranges noted over that
    // address, with their queue and submission, the first 400.)
    static WATCH: OnceLock<u64> = OnceLock::new();
    let watch = *WATCH.get_or_init(|| std::env::var("DS_NATIVE_ALONE_WB_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0));
    if watch != 0 {
        static N: AtomicU64 = AtomicU64::new(0);
        for &(a, n) in &out {
            if a <= watch && watch < a + n && N.fetch_add(1, Ordering::Relaxed) < 400 {
                let next = ALONE_WALKED.lock().get(&queue).copied().unwrap_or(0) + 1;
                crate::info!("native exec: alone mode: a written range [{a:#x}, +{n:#x}) over the watched {watch:#x}: queue {queue:#x} submission {next}");
            }
        }
    }
    note_writers(&out, queue);
    out
}

/// `alone_wb`'s ranges of a command's written ones (the pre-walk's too, `shadow::pre_stage`).
pub(super) fn wb_filter(wranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    if !alone_wb_on() {
        return out;
    }
    let (ca, cn) = crate::cullread::array_range();
    let all_end = MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES;
    for &(a, n) in wranges {
        if n == 0 {
            continue;
        }
        // (`DS_NATIVE_ALONE_EXACT_ALL=1`: every range in the map's window, whatever its size, its
        // writers tracked for the CPU's reads and its stores gathered.)
        if n <= WB_RANGE_MAX || (exact_all() && a >= MARKS_BASE && a + n <= all_end) {
            out.push((a, n));
        } else if cn != 0 && a < ca + cn && ca < a + n {
            let (lo, hi) = (a.max(ca), (a + n).min(ca + cn));
            out.push((lo, hi - lo));
        }
    }
    out
}

/// Alone mode: `ranges` written by the work of `queue`'s submission being walked, for the title's
/// reads (`alone_wait_writes`): each block's entries of this queue the range covers replaced, those
/// of submissions done dropped; past 256 entries a block keeps one a queue over all of it.
fn note_writers(ranges: &[(u64, u64)], queue: u32) {
    super::shadow::prewalk_verify(ranges, queue);
    // (Only the blocks the title's reads have looked at: noted for every block of every written
    // range, ~18% of the title's threads' time went here, most of the walk's, run -215429.)
    if ranges.is_empty() || !ALONE_ANY_WATCHED.load(Ordering::Relaxed) {
        return;
    }
    let mut parts: Vec<(u64, u64, u64)> = Vec::new();
    {
        let w = ALONE_WATCHED.lock();
        for &(a, n) in ranges {
            if n == 0 {
                continue;
            }
            for &b in w.range((a >> 16)..=((a + n - 1) >> 16)) {
                parts.push((b, a.max(b << 16), (a + n).min((b + 1) << 16)));
            }
        }
    }
    if parts.is_empty() {
        return;
    }
    let next = ALONE_WALKED.lock().get(&queue).copied().unwrap_or(0) + 1;
    let done = ALONE_DONE.lock().clone();
    let mut g = ALONE_WRITERS.lock();
    let m = g.get_or_insert_with(HashMap::new);
    {
        for (b, lo, hi) in parts {
            let v = m.entry(b).or_default();
            v.retain(|&(s0, e0, q, i)| !(q == queue && lo <= s0 && e0 <= hi) && done.get(&q).is_none_or(|&d| d < i));
            v.push((lo, hi, queue, next));
            if v.len() > 256 {
                let mut per: BTreeMap<u32, u64> = BTreeMap::new();
                for &(_, _, q, i) in v.iter() {
                    let e = per.entry(q).or_insert(0);
                    *e = (*e).max(i);
                }
                *v = per.into_iter().map(|(q, i)| (b << 16, (b + 1) << 16, q, i)).collect();
            }
        }
    }
}

/// Exact write-backs, where the work's pipeline is known: a marked pipeline's ranges in the map's
/// window are written back by the gather, dword by dword (their pages wanted), the rest by range;
/// an unmarked one's (`native::exec::MARKED_BLOCKS_MAX`) all by range.
fn exact_split(ranges: &[(u64, u64)], marked: bool) -> Vec<(u64, u64)> {
    if !exact_wb() || !marked {
        return ranges.to_vec();
    }
    let end = MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES;
    let w = WANTED.load(Ordering::Relaxed) as *const AtomicU32;
    // (Every page wanted already with `exact_all`: a range of a GiB was 262,144 atomics a
    // dispatch, gameplay's flips 47 s each, run -172129.)
    if !w.is_null() && !exact_all() {
        for &(a, n) in ranges.iter().filter(|&&(a, n)| a >= MARKS_BASE && a + n <= end) {
            for p in ((a - MARKS_BASE) >> 12)..=((a + n - 1 - MARKS_BASE) >> 12) {
                unsafe { (*w.add((p >> 5) as usize)).fetch_or(1 << (p & 31), Ordering::Relaxed) };
            }
        }
    }
    ranges.iter().copied().filter(|&(a, n)| a + n <= MARKS_BASE || a >= end).collect()
}

/// Exact write-backs: the gather's bitmap of the pages wanted (`WbGather::wanted`, mapped).
static WANTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Alone mode's exact write-backs (NATIVE-DESIGN.md 7k): the modules mark the dwords they store in
/// a written-bit map over [`MARKS_BASE`, +32 GiB), gathered and written to guest memory
/// (`DS_NATIVE_ALONE_EXACT=1`: on; off by default until the gathers are coarser).
pub(super) const MARKS_BASE: u64 = 0x10_0000_0000;

/// `DS_NATIVE_EXACT_DRAINS=0`: a take, a snapshot or an upload of pages the GPU wrote since the
/// last drain drains whether or not their results are in guest memory already, as before
/// 2026-12-06 (for the A/B; `Run::needs_drain`).
fn exact_drains() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXACT_DRAINS").ok().as_deref() != Some("0"))
}

fn exact_wb() -> bool {
    EXACT_ON.load(Ordering::Relaxed)
}

/// Alone mode's coherence model, on by default since 2026-11-29 (the gate's picture as main's, the
/// main menu's text drawn, the opening at speed once the gather's stores were joined): exact
/// write-backs (`DS_NATIVE_ALONE_EXACT`), guest memory imported (`DS_NATIVE_ALONE_IMPORTS`), the
/// model from the first frame (`DS_NATIVE_ALONE_COHERENT`) and the takes at execution
/// (`DS_NATIVE_ALONE_EXEC_TAKES`); each off with `=0` (diagnosis).
fn alone_default(name: &str) -> bool {
    std::env::var(name).ok().as_deref() != Some("0")
}

/// `DS_NATIVE_ALONE_NO_OWN=1` (with `DS_NATIVE_ALONE_EXACT_ALL`; diagnosis): no page becomes the
/// executor's own when its work writes it: every page the work reads is hashed against its last
/// upload and uploaded again when guest memory changed (the CPU's writes or the write-backs of the
/// GPU's), as main's front end 2 keeps guest memory the truth. With `native syncups` the uploads
/// are read after the GPU's effects, so they carry the executor's stores back unchanged.
fn no_own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    (*ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_NO_OWN").ok().as_deref() == Some("1")) || COHERENT.load(Ordering::Relaxed)) && exact_all()
}

/// `native coherent` (control; diagnosis, alone mode with exact write-backs): from now on every
/// page of the window is written back, written pages stay the CPU's (`no_own`) and the uploads
/// are read after the GPU's effects (`native syncups`): main's front end 2's model, slow, to be
/// switched on as a load begins (from the title it held the boot to ~0.3 flips a second).
pub fn request_coherent() {
    COHERENT.store(true, Ordering::Relaxed);
    SYNC_UPS.store(true, Ordering::Relaxed);
    let w = WANTED.load(Ordering::Relaxed);
    if w != 0 && exact_wb() {
        let bytes = (rdna::kernels::MARK_SPAN_BYTES / 4096 / 8) as usize;
        unsafe { std::ptr::write_bytes(w as *mut u8, 0xFF, bytes) };
    }
    crate::info!("native exec: alone mode: `native coherent`: every page written back, written pages the CPU's, uploads after the GPU's effects");
}

static COHERENT: AtomicBool = AtomicBool::new(false);

/// Alone mode: the executor's start done (its device, the written-bit map, the imports and the
/// coherence model on, or no executor). The walk waits for it before its first submission
/// (`Front::begin`): the model the walk follows (`exec_takes`, `exact_wb`) is set there, and the
/// walk is on the title's first submissions ~0.8 s before it. The commands walked before it had
/// their loads read on the GPU (`gpu_loads_on`) taken by no take: the boot's first GPU loads read
/// zeros from pages never copied (runs -101411 and -101852, the courtyard black in both, none of it
/// in two right runs), and a value made from them at the boot stays.
static EXEC_READY: AtomicBool = AtomicBool::new(false);

/// `EXEC_READY` waited for (at most two minutes; the executor's own wait for the translated
/// renderer's device is as long), the wait logged once.
fn exec_ready_wait() {
    if EXEC_READY.load(Ordering::Acquire) {
        return;
    }
    let t0 = Instant::now();
    while !EXEC_READY.load(Ordering::Acquire) && t0.elapsed() < Duration::from_secs(120) && !EXEC_STOP.load(Ordering::Relaxed) && !crate::gpu::shutting_down() {
        std::thread::sleep(Duration::from_millis(1));
    }
    crate::info!("native exec: alone mode: the walk waited {:.1} ms for the executor's start ({}): the coherence model from the first submission", t0.elapsed().as_secs_f64() * 1e3, if EXEC_READY.load(Ordering::Acquire) { "done" } else { "not done: walked on" });
    EXEC_READY.store(true, Ordering::Release);
}

/// `DS_NATIVE_ALONE_EXEC_TAKES=1` with the coherence model and imports (NATIVE-DESIGN.md 7k, the
/// frame-rate route's step 2): the walk no longer hashes, copies or snapshots the map window's
/// pages a command reads or writes; it lists them (`Op::Take`), and the executor takes the write
/// watch's marks of them as it reaches the command and copies the pages the CPU wrote (and those
/// it never copied) from imported guest memory by the GPU. Records' load words are read from
/// guest memory as the executor runs them.
pub(super) fn exec_takes() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    alone() && COHERENT.load(Ordering::Relaxed) && super::imports::on() && *ENV.get_or_init(|| alone_default("DS_NATIVE_ALONE_EXEC_TAKES"))
}

/// `exec_takes`: records' load words in pages GPU work wrote since the last drain come from the
/// mirror on the GPU before the command (`Exec::rec_loads`), the T#s' words excepted; the others
/// are read from guest memory as the command runs (`patch_from_guest`). Guest memory holds GPU
/// work's results only once a drain has made them: the tone curve's exposure, computed earlier in
/// the frame, was read a frame or more late, the scene twice as bright as main's (101 for 52,
/// run -184054). `DS_NATIVE_ALONE_MIRROR_LOADS=0` (diagnosis): all from guest memory, as before.
fn mirror_loads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_MIRROR_LOADS").ok().as_deref() != Some("0"))
}

/// `exec_takes`: the pages a look of the write watch covers, as a shift (`DS_NATIVE_ALONE_LOOK_KIB`,
/// a power of two, 64 at least, default 256). Looks of 64 MiB were a third as many and the takes
/// cost three times as much (~100 ms a heavy flip, run -222243): a look resets and hands over every
/// page the CPU wrote in its span, read by this stretch or not. 1 MiB against 4 (the default
/// until 2026-11-30): ~9,400 looks a heavy flip instead of ~4,300, the takes ~27.5 ms instead of
/// ~31 (runs -233536, -232510).
fn look_shift() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        // (256 KiB by default: with a take's due windows looked at by runs, smaller windows scan
        // fewer pages for the same ranges, the takes ~13.5 -> ~12.7 ms a heavy flip, run -031512.)
        let kib: u64 = std::env::var("DS_NATIVE_ALONE_LOOK_KIB").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        (kib.max(64).next_power_of_two() / 4).trailing_zeros()
    })
}

/// `DS_NATIVE_WALK_STREAM_OPS=<n>` (alone mode, 384 by default): a submission's ops sent to the
/// executor in parts of about this many while the walk is still on it (`Front::stream`), so the
/// executor starts on a large submission before the walk has finished it: the walk of a ~26,000
/// dword graphics submission took ~9 ms of a heavy frame's ~18 ms of the executor's idle (run
/// -030038). 0: a submission's ops sent once it is walked, as before 2026-11-30.
fn stream_ops() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| if alone() { std::env::var("DS_NATIVE_WALK_STREAM_OPS").ok().and_then(|v| v.parse().ok()).unwrap_or(384) } else { 0 })
}

/// `DS_NATIVE_EXEC_CHUNK_US=<us>` (alone mode): the command buffer being recorded handed to the GPU
/// once the op loop has recorded into it that long, so the GPU works on a large submission's first
/// part while the rest is recorded (2000: ~20 more a heavy flip, the executor's idle ~19 -> ~16 ms
/// a flip, run -025118). 0 by default since 2026-11-30 ~06:50: with a submission's ops handed over
/// in parts (`stream_ops`) it gained nothing (the executor busy ~44-46 ms a heavy flip without,
/// ~46-50 with, runs -052100, -052407, -052716), and with it on the executor's device was lost in
/// 8 of ~30 gate runs (NATIVE-FINDINGS.md), none in 3 without. Handed over only where the work
/// needs it then: submissions' ends, labels and flips.
fn chunk_us() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| if alone() { std::env::var("DS_NATIVE_EXEC_CHUNK_US").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 })
}

/// The title's ordering events the walk made barriers of: EVENT_WRITE by its type (0-63), and
/// ACQUIRE_MEM (64).
static EVENTS: [AtomicU64; 65] = [const { AtomicU64::new(0) }; 65];

/// `native set <name> 0|1` (control, A/B tests while the game runs): `stretch`.
pub fn set_switch(name: &str, on: bool) -> Result<(), String> {
    let v = match name {
        "stretch" => &::native::exec::AB_STRETCH,
        "loadfilter" => &AB_LOAD_FILTER,
        "rereadcpu" => &AB_REREAD_CPU,
        "recworker" => &::native::exec::AB_REC_WORKER,
        "arm" => &AB_ARM,
        "armcpu" => &AB_ARM_CPU,
        _ => return Err(format!("no switch {name} (stretch, loadfilter, rereadcpu, recworker, arm, armcpu)")),
    };
    v.store(on as u8, Ordering::Relaxed);
    SWITCH_GEN.fetch_add(1, Ordering::Relaxed);
    crate::info!("native exec: switch {name} {}", if on { "on" } else { "off" });
    Ok(())
}

/// Switch changes so far (`set_switch`): each ends an A/B phase (`Run::ab_phase`).
static SWITCH_GEN: AtomicU64 = AtomicU64::new(0);

/// `DS_NATIVE_ALONE_LOOK_RUNS=0`: a take's look a window, as before 2026-11-30. Otherwise one look
/// a run of neighbouring windows due (at most `LOOK_RUN_MAX` of them).
/// `DS_NATIVE_TAKE_OWNERS=1` (diagnosis): the takes counted by the engine allocator owning their
/// pages (looks, looks finding writes, pages copied), reported with the executor's work.
/// Where in its frame a submission falls for `take_owners`: the first, the 2nd-4th, the 5th-11th,
/// later.
fn frame_bucket(subs: u64) -> u8 {
    match subs {
        0 => 0,
        1..=3 => 1,
        4..=10 => 2,
        _ => 3,
    }
}

/// `DS_NATIVE_ZERO_AUDIT=1` (diagnosis): each page a take would fill with zeros read from guest
/// memory at the decision; one holding data copied instead and logged, as written since the look
/// (the OS marks it written by then) or a write the zero marks missed (run -073032: 346,561 read,
/// 2 written since the look, none missed).
fn zero_audit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ZERO_AUDIT").ok().as_deref() == Some("1"))
}

fn take_owners() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS_NATIVE_TAKE_OWNERS").ok().as_deref(), Some("1" | "2")))
}

/// `DS_NATIVE_GATHER_OWNERS=1` (diagnosis): the pages the work before each gather may have
/// written (`dirty_gather`, its written ranges' pages; the GPU's own touched-page lists are
/// `DS_NATIVE_WB_OWNERS`') by the engine allocator owning them, a flip over each window
/// (`window`'s report). At the level load ~224,000 a flip summed over the gathers, ~96% the
/// GPU-type `PageAllocator`'s (NATIVE-FINDINGS.md 2026-12-04 morning).
/// The gathers' census (`DS_NATIVE_WB_OWNERS=1`) at a window's mark: the last complete census
/// flip's gathers in the executor's order, each with its point, queue, touched pages and their
/// largest owners (diagnosis, 2026-12-04).
fn gather_seq_report(window: &str, seq: &mut Vec<(u64, u32, u32, Vec<(u8, u32)>, Vec<(u64, u32)>)>) {
    let mut flips: Vec<u64> = seq.iter().map(|e| e.0 >> 32).collect();
    flips.dedup();
    let Some(&f) = flips.iter().rev().nth(1) else { return };
    let names = crate::engine::names();
    let nm = |o: u8| names.get(&o).cloned().unwrap_or_else(|| format!("owner {o}"));
    let all: Vec<&(u64, u32, u32, Vec<(u8, u32)>, Vec<(u64, u32)>)> = seq.iter().filter(|e| e.0 >> 32 == f).collect();
    let total: u64 = all.iter().map(|e| e.1 as u64).sum();
    crate::info!("native exec: window \"{window}\": the gathers of census flip {f} in order (DS_NATIVE_WB_OWNERS): {} gathers, {total} touched pages", all.len());
    for (i, (tag, count, read, top, wtop)) in all.iter().enumerate() {
        let kind = match (tag >> 24) & 0xff {
            1 => "the flip",
            2 => "a submission's end",
            3 => "forced",
            _ => "other",
        };
        let q = (tag >> 8) & 0xffff;
        let read = (*read).max(1) as f64;
        let s: Vec<String> = top.iter().map(|(o, c)| format!("{} {:.0}%", nm(*o), *c as f64 * 100.0 / read)).collect();
        let w: Vec<String> = wtop.iter().map(|(h, c)| format!("{h:016x} {:.0}%", *c as f64 * 100.0 / read)).collect();
        crate::info!("native exec:   gather {i}: {kind} of queue {q:#x}: {count} pages ({}); in the written ranges of {}", s.join(", "), if w.is_empty() { "none noted".to_string() } else { w.join(", ") });
    }
    seq.clear();
}

/// The title's buffer clear (`cs_memset32`: dst[i] = src[i mod n] for i < count).
const CS_MEMSET32: u64 = 0x9bd4e2b821404a17;

/// `DS_NATIVE_CLEAR_READS`: a clear's written ranges' pages marked (`native::exec::CLEAR_PAGES`)
/// and its ranges counted.
fn clear_mark(wb: &[(u64, u64)]) {
    use ::native::exec::{CLEAR_BASE, CLEAR_PAGES};
    CLEAR_BASE.store(MARKS_BASE, Ordering::Relaxed);
    let end = MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES;
    let mut r = super::shadow::CLEAR_RANGES.lock();
    let r = r.get_or_insert_with(std::collections::BTreeMap::new);
    for &(a, n) in wb {
        let e = r.entry(a).or_insert((n, 0));
        e.0 = e.0.max(n);
        e.1 += 1;
        let (p0, p1) = (a.max(MARKS_BASE), (a + n).min(end));
        let mut p = p0 & !(PAGE - 1);
        while p < p1 {
            let i = (p - MARKS_BASE) >> 12;
            CLEAR_PAGES[(i / 64) as usize].fetch_or(1 << (i % 64), Ordering::Relaxed);
            p += PAGE;
        }
    }
}

/// The title's buffer clears held (core system 2, 2026-12-04; on by default in alone mode,
/// `DS_NATIVE_CLEAR_HOLD=0` off, `=<n>` the flips of steady play before the holds, 64 by
/// default; the level load +2.5% and the turn +4.3%, NATIVE-FINDINGS.md): the MiBs the title's
/// buffer clears (`cs_memset32`) write whole, flip after flip, that the front never reads are
/// held as the GPU-private memory is (`Run::private_flip`): their GPU stores set no marks, so the
/// gathers never store them into guest memory. On the census of 2026-12-04
/// (`DS_NATIVE_CLEAR_READS`, runs -105232 to -110308) the title's 8 MiB buffer cleared every flip
/// was ~2,048 of the ~4,960 pages the first group's gathers stored at the title's first wait, and
/// no thread of ours read it since the boot. Learned by range and held only in steady play: a
/// clear's range (its whole MiBs) once it was cleared at 64 flips or more and at one of the last
/// 32 and the front never read any of it, after `clear_hold()` flips in a row of 500 draws or
/// more, all released at 8 flips in a row with fewer (a loading screen, the menus). A range the
/// front reads in part (`clear_watch_read`) is never held again: released at the next flip if it was,
/// and logged (that first read was stale). Held from the menus on, the GPU-built descriptor
/// tables' range was read stale in the loading (-111542 per MiB after 16 flips, -112257 by range
/// once the front had read a small range in the menus: at flip 1201 both, and 2678 in the first).
/// The held memory's words stay in the mirror: a release leaves guest memory as it was at the
/// hold until the GPU writes those words again (the title clears these every flip).
fn clear_hold() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| match std::env::var("DS_NATIVE_CLEAR_HOLD").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(0) => 0,
        Some(1) | None => 64,
        Some(n) => n,
    })
}

/// `clear_hold`: the MiBs of the written-bit map's span (from `MARKS_BASE`, a bit each) a clear
/// wrote whole with no read of the front's seen since (`CLEAR_WATCH`), those the front read
/// (`CLEAR_READ_MIBS`: never held), and those `Run::private_flip` holds (`CLEAR_HELD`), with the
/// front's reads of a held one (`CLEAR_HELD_READS`: stale words read).
static CLEAR_WATCH: [AtomicU64; 512] = [const { AtomicU64::new(0) }; 512];
static CLEAR_READ_MIBS: [AtomicU64; 512] = [const { AtomicU64::new(0) }; 512];
static CLEAR_HELD: [AtomicU64; 512] = [const { AtomicU64::new(0) }; 512];
static CLEAR_WATCHING: AtomicBool = AtomicBool::new(false);
static CLEAR_HELD_READS: AtomicU64 = AtomicU64::new(0);
/// `gpu_private_watch`: the held clears' pages the CPU touched (any thread, ours too).
static CLEAR_TOUCHED: AtomicU64 = AtomicU64::new(0);

/// `clear_hold`: guest [a, a + n) read by the front (`shadow::Guest`, `SnapMem`). A watched MiB's
/// first read marks it read: never held again, and released at the next flip if held.
#[inline]
pub(super) fn clear_watch_read(a: u64, n: u64) {
    if !CLEAR_WATCHING.load(Ordering::Relaxed) || n == 0 || a.saturating_add(n) <= MARKS_BASE {
        return;
    }
    let (m0, m1) = ((a.max(MARKS_BASE) - MARKS_BASE) >> 20, ((a + n - 1 - MARKS_BASE) >> 20).min(32767));
    for m in m0..=m1 {
        let (w, b) = ((m / 64) as usize, 1u64 << (m % 64));
        if CLEAR_WATCH[w].load(Ordering::Relaxed) & b == 0 {
            continue;
        }
        CLEAR_WATCH[w].fetch_and(!b, Ordering::Relaxed);
        CLEAR_READ_MIBS[w].fetch_or(b, Ordering::Relaxed);
        if CLEAR_HELD[w].load(Ordering::Relaxed) & b != 0 && CLEAR_HELD_READS.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::warn!("native exec: the title's buffer clears (DS_NATIVE_CLEAR_HOLD): the front read held MiB {:#x} ({a:#x}+{n:#x}), its words there stale; released at the next flip", MARKS_BASE + (m << 20));
        }
    }
}

/// `clear_hold`: a clear's written ranges noted by their first byte (the largest size, the flips
/// they were cleared at, the last, their engine owner) and every MiB they touch watched for the
/// front's reads.
fn clear_learn(ranges: &mut HashMap<u64, (u64, u32, u64, u8)>, flips: u64, wb: &[(u64, u64)]) {
    let end = MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES;
    for &(a, n) in wb {
        let (a0, a1) = (a.max(MARKS_BASE), a.saturating_add(n).min(end));
        if a1 <= a0 {
            continue;
        }
        let owner = crate::engine::owner(a0);
        let e = ranges.entry(a0).or_insert((a1 - a0, 0, u64::MAX, owner));
        if e.3 != owner {
            *e = (a1 - a0, 0, u64::MAX, owner);
        }
        e.0 = e.0.max(a1 - a0);
        if e.2 != flips {
            e.1 += 1;
            e.2 = flips;
        }
        for m in ((a0 - MARKS_BASE) >> 20)..=((a1 - 1 - MARKS_BASE) >> 20) {
            let (w, b) = ((m / 64) as usize, 1u64 << (m % 64));
            if CLEAR_READ_MIBS[w].load(Ordering::Relaxed) & b == 0 && CLEAR_WATCH[w].load(Ordering::Relaxed) & b == 0 {
                CLEAR_WATCH[w].fetch_or(b, Ordering::Relaxed);
                CLEAR_WATCHING.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// The gathers' census: a dispatch's or draw's written ranges noted for the census flip's next
/// gather (`XStats::wbc_writers`).
fn wbc_note(st: &mut XStats, on: bool, flip: u64, prog: u64, wb: &[(u64, u64)]) {
    if !on || !::native::exec::wb_owners_on() {
        return;
    }
    if st.wbc_idx.0 != flip {
        st.wbc_idx = (flip, 0);
    }
    let v = st.wbc_writers.entry((flip << 8) | (st.wbc_idx.1 & 0xff)).or_default();
    for &(a, n) in wb {
        v.push((prog, a >> 12, (a + n + PAGE - 1) >> 12));
    }
}

/// The gathers' census: the four programs whose written ranges (merged by program) hold the most
/// of a gather's pages read (indices from `window`), with their counts.
fn wbc_match(window: u64, pages: &[u32], writers: Vec<(u64, u64, u64)>) -> Vec<(u64, u32)> {
    let mut sorted: Vec<u64> = pages.iter().map(|&p| (window >> 12) + p as u64).collect();
    sorted.sort_unstable();
    let mut by: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    for (h, p0, p1) in writers {
        by.entry(h).or_default().push((p0, p1));
    }
    let mut out: Vec<(u64, u32)> = Vec::new();
    for (h, mut r) in by {
        r.sort_unstable();
        let mut n = 0usize;
        let mut end = 0u64;
        for (p0, p1) in r {
            let p0 = p0.max(end);
            if p1 <= p0 {
                continue;
            }
            n += sorted.partition_point(|&x| x < p1) - sorted.partition_point(|&x| x < p0);
            end = p1;
        }
        if n > 0 {
            out.push((h, n as u32));
        }
    }
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out.truncate(4);
    out
}

fn gather_owners() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GATHER_OWNERS").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_TAKE_OWNERS=1` counts too the pages a take with no look would copy (a map entry a
/// page read: the run slows to 6-9 flips a second); `=2` leaves that count out.
fn take_owners_blind() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_TAKE_OWNERS").ok().as_deref() == Some("1"))
}

fn look_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_LOOK_RUNS").ok().as_deref() != Some("0"))
}
const LOOK_RUN_MAX: usize = 64;

/// `DS_NATIVE_ALONE_MERGED_TAKES=0`: a take before every command, as before 2026-11-30. Otherwise
/// one take a stretch of a submission (its start to a wait, a wait to the next or to its end), at
/// the stretch's start: the walk lists a whole submission at once, so the title's writes its
/// commands read are all done by then, and only a wait can bring writes the commands after it
/// read. A take a command was ~13,000 ops a heavy flip (~20 ms of the executor's thread).
/// `DS_NATIVE_WATCH_BASES=<hex base>[:<hex len>]+...` (diagnosis): for 3 walk flips from
/// `DS_NATIVE_WATCH_FROM` (default 2900), every dispatch that reads or stores an image at a watched
/// base, or writes a buffer range over one (64 KiB unless a length is given), and every draw into
/// one, logged in the walk's order: a chain's writers and readers of its images.
fn watch_bases() -> &'static [(u64, u64)] {
    static W: OnceLock<Vec<(u64, u64)>> = OnceLock::new();
    W.get_or_init(|| {
        std::env::var("DS_NATIVE_WATCH_BASES")
            .unwrap_or_default()
            .split(['+', ','])
            .filter_map(|e| {
                let mut it = e.trim().split(':');
                let b = u64::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
                let n = it.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0x10000);
                Some((b, n))
            })
            .collect()
    })
}

fn watch_on(flip: u64) -> bool {
    static F: OnceLock<u64> = OnceLock::new();
    let f = *F.get_or_init(|| std::env::var("DS_NATIVE_WATCH_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(2900));
    !watch_bases().is_empty() && flip >= f && flip < f + 3
}

fn watched(b: u64) -> bool {
    watch_bases().iter().any(|&(s, n)| b >= s && b < s + n)
}

/// `DS_NATIVE_LABEL_WATCH=<hex address>` (diagnosis): every wait on that label as the executor
/// passes it (the walk's value, the executor's own and whether fresh, guest memory's now), every CP
/// write of it and every effect that writes it, logged with the queue and the executor's flip (at
/// most 3,000 lines).
fn label_watch() -> u64 {
    static A: OnceLock<u64> = OnceLock::new();
    *A.get_or_init(|| std::env::var("DS_NATIVE_LABEL_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0))
}

static LABEL_LINES: AtomicU64 = AtomicU64::new(0);

fn label_line() -> bool {
    LABEL_LINES.fetch_add(1, Ordering::Relaxed) < 3000
}

/// `DS_NATIVE_ORDER_WATCH=<consumer hash>,<producer hash>` (diagnosis): a consumer program that runs
/// with no run of its producer since its own last run, logged with its queue's last passed wait.
fn order_watch() -> Option<(u64, u64)> {
    static W: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    *W.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_ORDER_WATCH").ok()?;
        let mut it = v.split(',').filter_map(|s| u64::from_str_radix(s.trim(), 16).ok());
        Some((it.next()?, it.next()?))
    })
}

/// The player suite's frame windows (the title's `dsport-frames: <name>` marks, `reset` at a
/// window's start; `window_mark`): at its next flip the walk logs its time since the last mark,
/// and the executor makes its time report (`Run::report_time`), from the first mark at the marks
/// only. So each area's window says which stage its frames waited for.
static WINDOW_MARK_EXEC: parking_lot::Mutex<Option<String>> = parking_lot::Mutex::new(None);
static WINDOW_MARK_WALK: parking_lot::Mutex<Option<String>> = parking_lot::Mutex::new(None);
static WINDOWS: AtomicBool = AtomicBool::new(false);

/// The executor's running totals (the hitch census, NATIVE-DESIGN.md 9 step 1): its time busy,
/// idle and blocked, by kind of op, its GPU's busy time and its waits for it, its pipelines made
/// on its thread and its waits for the workers' (counts, times), its draws and dispatches, and
/// the title's reads of GPU results that waited (count, us). Published by the executor's thread
/// (`Run::publish`, `LIVE`), copied at each presented flip (`present_mark`); `explain_frame`
/// takes the difference over a frame.
#[derive(Clone, Copy)]
struct ExecSample {
    flips: u64,
    busy: Duration,
    idle: Duration,
    blocked: Duration,
    kinds: [Duration; 16],
    gpu_ns: u64,
    wait_ns: u64,
    cs: [u64; 2],
    cs_t: [Duration; 2],
    gfx: [u64; 2],
    gfx_t: [Duration; 2],
    draws: u64,
    dispatches: u64,
    reads: [u64; 2],
    /// The draws' time by part (`Run::draw`): their state and pipeline, their images, their
    /// targets and their recording.
    dparts: [Duration; 4],
    /// The dispatches' placing, images and recording (`Run::dispatch`).
    xparts: [Duration; 3],
    /// The executor's thread's cycles on a CPU (QueryThreadCycleTime), the time-stamp counter and
    /// the clock then: the share of a frame its thread was not on a CPU (waiting in the kernel, or
    /// put off it for other threads), beside its busy time.
    cyc: u64,
    tsc: u64,
    at: Instant,
}

static LIVE: parking_lot::Mutex<Option<ExecSample>> = parking_lot::Mutex::new(None);
static AT_PRESENTS: parking_lot::Mutex<VecDeque<(u64, ExecSample)>> = parking_lot::Mutex::new(VecDeque::new());
static PUBLISH_N: AtomicU64 = AtomicU64::new(0);

/// A presented flip at `us` (`gpu::hitch::flip`): the executor's totals now kept for it.
pub fn present_mark(us: u64) {
    let Some(x) = *LIVE.lock() else { return };
    let mut g = AT_PRESENTS.lock();
    if g.len() >= 256 {
        g.pop_front();
    }
    g.push_back((us, x));
}

/// The executor's split of a presented frame [a, b] (the presents' times, us on
/// `gpu::hitch::now_us`'s clock; a hitch's line, `gpu::hitch::flip`): its totals at the two
/// presents' marks, differenced.
pub fn explain_frame(a: u64, b: u64) -> Option<String> {
    let g = AT_PRESENTS.lock();
    let y = g.iter().rev().find(|(t, _)| *t <= b)?.1;
    let x = g.iter().rev().find(|(t, _)| *t <= a)?.1;
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let mut k: Vec<(usize, Duration)> = (0..16).map(|i| (i, y.kinds[i].saturating_sub(x.kinds[i]))).filter(|v| v.1 >= Duration::from_micros(500)).collect();
    k.sort_by(|p, q| q.1.cmp(&p.1));
    let mut kinds: Vec<String> = k.iter().take(5).map(|(i, t)| format!("{} {:.1}", OP_KINDS[*i], ms(*t))).collect();
    // (The draws' parts beside them, 2 ms or more of them: what of a draw an arrival's frames pay
    // for, NATIVE-DESIGN.md 9.)
    let dp: Vec<Duration> = (0..4).map(|i| y.dparts[i].saturating_sub(x.dparts[i])).collect();
    if dp.iter().sum::<Duration>() >= Duration::from_millis(2) {
        if let Some(s) = kinds.iter_mut().find(|s| s.starts_with("draws ")) {
            s.push_str(&format!(" [state and pipeline {:.1}, images {:.1}, targets {:.1}, recording {:.1}]", ms(dp[0]), ms(dp[1]), ms(dp[2]), ms(dp[3])));
        }
    }
    let xp: Vec<Duration> = (0..3).map(|i| y.xparts[i].saturating_sub(x.xparts[i])).collect();
    let xd = y.kinds[1].saturating_sub(x.kinds[1]);
    if xd >= Duration::from_millis(2) {
        if let Some(s) = kinds.iter_mut().find(|s| s.starts_with("dispatches ")) {
            s.push_str(&format!(" [state, pipelines and run members {:.1}, placing {:.1}, images {:.1}, recording {:.1}]", ms(xd.saturating_sub(xp.iter().sum())), ms(xp[0]), ms(xp[1]), ms(xp[2])));
        }
    }
    let pipes = |n: [u64; 2], m: [u64; 2], t: [Duration; 2], u: [Duration; 2]| format!("{} made on its thread ({:.0} ms), {} waited for ({:.0} ms)", n[0] - m[0], ms(t[0].saturating_sub(u[0])), n[1] - m[1], ms(t[1].saturating_sub(u[1])));
    let span = ms(y.at.saturating_duration_since(x.at));
    let on_cpu = if y.tsc > x.tsc { span * y.cyc.saturating_sub(x.cyc) as f64 / (y.tsc - x.tsc) as f64 } else { 0.0 };
    Some(format!(
        "the executor's flips {}..{}: busy {:.1} ms ({}), idle {:.1}, blocked {:.1}; its thread on a CPU {:.1} ms of {:.1}; {} draws, {} dispatches; its GPU busy {:.1} ms, its waits for it {:.1} ms; compute pipelines {}; graphics {}; the title's reads of GPU results waiting {} ({:.1} ms)",
        x.flips,
        y.flips,
        ms(y.busy.saturating_sub(x.busy)),
        if kinds.is_empty() { "-".to_string() } else { kinds.join(", ") },
        ms(y.idle.saturating_sub(x.idle)),
        ms(y.blocked.saturating_sub(x.blocked)),
        on_cpu,
        span,
        y.draws - x.draws,
        y.dispatches - x.dispatches,
        y.gpu_ns.saturating_sub(x.gpu_ns) as f64 / 1e6,
        y.wait_ns.saturating_sub(x.wait_ns) as f64 / 1e6,
        pipes(y.cs, x.cs, y.cs_t, x.cs_t),
        pipes(y.gfx, x.gfx, y.gfx_t, x.gfx_t),
        y.reads[0] - x.reads[0],
        y.reads[1].saturating_sub(x.reads[1]) as f64 / 1e3
    ))
}

/// A frame window's mark (`WINDOW_MARK_EXEC`).
pub fn window_mark(name: &str) {
    WINDOWS.store(true, Ordering::Relaxed);
    // (A window's end and the next one's `reset` come in one frame: the name kept.)
    for slot in [&WINDOW_MARK_EXEC, &WINDOW_MARK_WALK] {
        let mut g = slot.lock();
        if name != "reset" || g.as_deref().is_none_or(|n| n == "reset") {
            *g = Some(name.to_string());
        }
    }
}

/// A compute pipeline's key in `Run::pipes`: the program's identity (`shadow::prog_id`, the same
/// across runs: the preparation's records, `prep`), wave size, group size, RSRC2, its images'
/// number classes and batched mode.
type PipeKey = (u64, bool, [u32; 3], u32, u64, bool);

/// Compute pipelines built ahead of their first dispatch on worker threads: the executor looks at
/// each submission's dispatches as it takes them (`Run::take`), and the first time it meets a
/// program it starts that dispatch's pipeline on a worker; at the dispatch it takes the pipeline
/// built, or waits for the one being built, instead of translating and compiling it on its own
/// thread (~0.3-1 s a pipeline: each teleport's arrival stalled 70-635 ms a flip on them one by
/// one, run -102603). The draws' graphics pipelines the same way (2026-12-01, NATIVE-DESIGN.md
/// 8.1): the first time the look-ahead meets a pair of stages, that draw's pipeline is started on
/// a worker (`DS_NATIVE_PREBUILD_GFX=0`: made at the draw on the executor's thread, as before).
/// `DS_NATIVE_PREBUILD=0`: off; `DS_NATIVE_PREBUILD_WORKERS=<n>` the workers (default a quarter
/// of the logical CPUs, 2 to 6).
struct Prebuild {
    tx: std::sync::mpsc::Sender<(PreKey, PreJob)>,
    /// The preparation's jobs (`Run::start_prep`), taken when no look-ahead job waits.
    tx_prep: std::sync::mpsc::Sender<(PreKey, PreJob)>,
    done: std::sync::Arc<(parking_lot::Mutex<HashMap<PreKey, PreOut>>, parking_lot::Condvar)>,
    /// Keys whose build a worker began or that the executor made itself (`take`): a job queued for
    /// one is passed over.
    claimed: std::sync::Arc<parking_lot::Mutex<HashSet<PreKey>>>,
    inflight: HashSet<PreKey>,
    /// Keys handed to the look-ahead's queue (`tx`) and to the background's (`tx_prep`) by
    /// `begin`, each handed once.
    front: HashSet<PreKey>,
    back: HashSet<PreKey>,
    /// The preparation's keys not yet taken (`take`), and those taken built.
    prep_keys: HashSet<PreKey>,
    prep_taken: u64,
    /// The background's jobs running below normal priority, by key: their worker's thread handle
    /// (`take` raises it back while the executor waits for one), and the raises so far.
    low: std::sync::Arc<parking_lot::Mutex<HashMap<PreKey, usize>>>,
    raised: u64,
    /// Programs the look-ahead has met (`Run::take`), the draws' pairs of stages (vertex and
    /// pixel programs) and the last draw's pair.
    seen: HashSet<u64>,
    seen_pairs: HashSet<(u64, u64)>,
    last_pair: (u64, u64),
    /// The dispatches' shapes the look-ahead has met (`cs_shape`: a program with its wave size,
    /// group size and RSRC2) and the last one.
    seen_shapes: HashSet<u64>,
    last_shape: u64,
    /// When each key was handed to the workers and by whom (`BEGUN_BY`): a wait's or an inline
    /// build's cause in the hitch census (NATIVE-DESIGN.md 9 step 1).
    began: HashMap<PreKey, (Instant, u8)>,
    /// The last `take` found its key's job still queued, not begun by a worker (the executor makes
    /// it): how long it had been queued and by whom (`BEGUN_BY`).
    unbegun: Option<(Duration, u8)>,
}

/// Who handed a pipeline to the workers (`Prebuild::began`).
const BEGUN_BY: [&str; 4] = ["the look-ahead", "the queued work at a miss", "the preparation", "the background (a variant swapped in once made)"];

/// The hitch census (NATIVE-DESIGN.md 9 step 1): the executor's wait of `waited` for a pipeline a
/// worker builds, with when and by whom it was begun and its build's time.
fn note_pipe_wait(what: &str, waited: Duration, began: Option<(Instant, u8)>, (built, translated, cpu): (Duration, Duration, Duration)) {
    use crate::gpu::hitch;
    let t0 = Instant::now().checked_sub(waited).unwrap_or_else(Instant::now);
    hitch::note_since(hitch::Kind::PipeWait, t0, || {
        let by = match began {
            Some((at, b)) => format!("begun {:.0} ms before its use by {}", at.elapsed().saturating_sub(waited).as_secs_f64() * 1e3, BEGUN_BY[b as usize % BEGUN_BY.len()]),
            None => "begun by ?".to_string(),
        };
        format!("{what}: {by}, built in {:.0} ms on a worker (its translation {:.1} ms, the thread's CPU time {:.1} ms)", built.as_secs_f64() * 1e3, translated.as_secs_f64() * 1e3, cpu.as_secs_f64() * 1e3)
    });
}

/// The hitch census: a pipeline made just now on the executor's thread in `made` (its
/// translation `translated` of it first, then the driver's part), and why it was not begun ahead.
fn note_pipe_inline(what: &str, made: Duration, translated: Duration, why: &str) {
    use crate::gpu::hitch;
    let end = hitch::now_us();
    let start = end.saturating_sub(made.as_micros() as u64);
    let mid = (start + translated.as_micros() as u64).min(end);
    hitch::note(hitch::Kind::Translate, start, mid, || format!("{what} on the executor's thread ({why})"));
    hitch::note(hitch::Kind::Pipeline, mid, end, || format!("{what} on the executor's thread ({why})"));
}

/// A pipeline the workers build (`Prebuild`): a dispatch's by its key, a draw's by its key's hash
/// (`gfx_key_hash`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PreKey {
    Cs(PipeKey),
    Gfx(u64),
}

/// What a worker builds: a compute program with its spec, or a draw's stages with their specs and
/// the state its pipeline bakes.
enum PreJob {
    Cs(&'static Prog, rdna::translate::Spec),
    Gfx(Box<GfxJob>),
    /// A variant kept from earlier runs, its programs read back on the worker (`prep`), and
    /// whether the device has partitioned subgroups (`exact_marks`).
    Prep(Box<super::prep::Variant>, bool),
}

struct GfxJob {
    vs: &'static Prog,
    vspec: rdna::translate::Spec,
    ps: Option<(&'static Prog, rdna::translate::Spec)>,
    desc: ::native::exec::GfxDesc,
}

enum PreOut {
    Cs(Result<::native::exec::Built, String>),
    Gfx(Result<::native::exec::BuiltGfx, String>),
    /// A kept variant whose programs did not read back: made by the executor at its first use.
    Missing,
}

/// A kept variant's pipeline, on a worker (`PreJob::Prep`): its programs read back, its specs made
/// as the executor makes them (`cs_spec`, `gfx_specs_of`).
fn build_prepared(f: &::native::exec::PipeFactory, v: &super::prep::Variant, part: bool) -> PreOut {
    use super::prep::Variant as V;
    match v {
        V::Cs { prog, wave64, local, rsrc2, classes, batched } => {
            let Some(p) = super::prep::program(*prog) else { return PreOut::Missing };
            let spec = cs_spec(p, *wave64, *local, *rsrc2, classes, *batched, part);
            PreOut::Cs(::native::exec::build_compute(f, p.hash, &p.insts, &p.plan, &spec))
        }
        V::Gfx { vs, ps, vclasses, pclasses, desc, ps_state, vs_wave64, base_instance } => {
            let Some(v) = super::prep::program(*vs) else { return PreOut::Missing };
            let p = match ps {
                Some(id) => match super::prep::program(*id) {
                    Some(p) => Some(p),
                    None => return PreOut::Missing,
                },
                None => None,
            };
            let (vspec, pspec) = gfx_specs_of(v, p, vclasses, pclasses, ps_state, *vs_wave64, *base_instance, part);
            PreOut::Gfx(::native::exec::build_gfx(f, v.hash, p.map_or(0, |x| x.hash), (&v.insts, &v.plan, &vspec), p.zip(pspec.as_ref()).map(|(x, s)| (&x.insts[..], &x.plan, s)), desc))
        }
    }
}

/// A compute pipeline's spec (`Run::pipe_spec`; the preparation's, `build_prepared`).
pub(super) fn cs_spec(prog: &Prog, wave64: bool, local: [u32; 3], rsrc2: u32, classes: &[(usize, rdna::translate::NumClass)], batched: bool, partitioned: bool) -> rdna::translate::Spec {
    let mut spec = prog.spec.clone();
    spec.batched = batched;
    spec.cs_local_size = local;
    spec.cs_rsrc2 = rsrc2;
    apply_classes(&mut spec, classes);
    spec.wave64 = wave64;
    // (Alone mode's exact write-backs: its stores set their dwords' bits, NATIVE-DESIGN.md 7k.)
    exact_marks(&mut spec, partitioned);
    spec
}

/// A draw's stages' specs for its graphics pipeline (`Run::gfx_specs`; the preparation's,
/// `build_prepared`).
#[allow(clippy::too_many_arguments)]
fn gfx_specs_of(vs: &Prog, ps: Option<&Prog>, vclasses: &[(usize, rdna::translate::NumClass)], pclasses: &[(usize, rdna::translate::NumClass)], ps_state: &super::draws::PsState, vs_wave64: bool, base_instance: Option<u16>, partitioned: bool) -> (rdna::translate::Spec, Option<rdna::translate::Spec>) {
    (vs_spec_of(vs, vclasses, vs_wave64, base_instance, partitioned), ps.map(|x| ps_spec_of(x, pclasses, ps_state, partitioned)))
}

/// A draw's vertex stage's spec (`gfx_specs_of`; the preparation's, `libprep`).
pub(super) fn vs_spec_of(vs: &Prog, vclasses: &[(usize, rdna::translate::NumClass)], vs_wave64: bool, base_instance: Option<u16>, partitioned: bool) -> rdna::translate::Spec {
    let mut vspec = vs.spec.clone();
    apply_classes(&mut vspec, vclasses);
    vspec.wave64 = vs_wave64;
    vspec.base_instance_sgpr = base_instance.map(|k| 8 + k);
    exact_marks(&mut vspec, partitioned);
    vspec
}

/// A draw's pixel stage's spec (`gfx_specs_of`; the preparation's, `libprep`).
pub(super) fn ps_spec_of(ps: &Prog, pclasses: &[(usize, rdna::translate::NumClass)], ps_state: &super::draws::PsState, partitioned: bool) -> rdna::translate::Spec {
    let mut s = ps.spec.clone();
    ps_state.apply(&mut s);
    apply_classes(&mut s, pclasses);
    exact_marks(&mut s, partitioned);
    s
}

fn prebuild_gfx_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PREBUILD_GFX").ok().as_deref() != Some("0"))
}

fn prebuild_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PREBUILD").ok().as_deref() != Some("0"))
}


/// `DS_NATIVE_MISS_AHEAD=0`: a pipeline missing at its use made alone on the executor's thread,
/// the queued work's other missing ones each at its own use, as before 2026-12-05
/// (`Run::miss_ahead`).
/// `DS_NATIVE_GENERAL=0`: a dispatch's variant made or waited for at its first use, as before
/// 2026-12-05. On (the default, NATIVE-DESIGN.md 9 step 2): its program's general form (typed
/// buffers' formats decoded at run time, the LOD statistics switched by its views' own bit) is
/// what a miss makes and what serves until the variant, made on a worker in the background, is
/// done: a format or LOD use not met before costs a program met before no wait.
fn general_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GENERAL").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_BATCH_LATER=0`: a program made batched waits for its batched pipeline at its next
/// dispatch, as before 2026-12-05 night. On by default: that pipeline made on a worker, the
/// dispatches made alone meanwhile (`Exec::dispatch`).
fn batch_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BATCH_LATER").ok().as_deref() != Some("0"))
}

/// A command's general form's classes (`general_classes`), and where integer classes remain only
/// on images its program never samples (`Prog::dyn_images`), those images' entries made float and
/// `DYN_FORM` added: its dynamic form, prepared beside the general form, serves them while the
/// variant is made (NATIVE-DESIGN.md 9; the compute variants play met with integer classes were
/// 267 of 3,321, 263 of them on such images, 2026-12-06).
pub(super) fn general_of(prog: &Prog, classes: &[(usize, rdna::translate::NumClass)]) -> Vec<(usize, rdna::translate::NumClass)> {
    use rdna::translate::NumClass::Float;
    let mut g = general_classes(classes);
    let dynamic = |r: usize| r < 64 && prog.dyn_images >> r & 1 != 0;
    if prog.dyn_images == 0 || !g.iter().any(|&(_, c)| c != Float) || !g.iter().all(|&(r, c)| c == Float || dynamic(r)) {
        return g;
    }
    for e in g.iter_mut().filter(|e| dynamic(e.0)) {
        e.1 = Float;
    }
    g.push((DYN_FORM, rdna::translate::NumClass::Uint));
    g
}

/// The image classes' entry of a program's dynamic form (`general_of`, `apply_classes`:
/// `Spec::dyn_classes`). Not a resource, as `LOD_OFF` (`prep`'s lines: `65534.u`).
pub(super) const DYN_FORM: usize = 0xFFFE;
/// `class_key`'s part for `DYN_FORM`.
const DYN_FORM_KEY: u64 = 0xD1B5_4A32_D192_ED03;

/// A command's classes without its variant's entries (`LOD_OFF`, `FMT_TAG`): its general form's.
pub(super) fn general_classes(classes: &[(usize, rdna::translate::NumClass)]) -> Vec<(usize, rdna::translate::NumClass)> {
    classes.iter().copied().filter(|&(r, _)| r != LOD_OFF && r & FMT_TAG == 0).collect()
}

fn miss_ahead_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MISS_AHEAD").ok().as_deref() != Some("0"))
}

/// The calling thread below normal priority (`low`) or back to normal.
fn set_priority(low: bool) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL};
    unsafe { SetThreadPriority(GetCurrentThread(), if low { THREAD_PRIORITY_BELOW_NORMAL } else { THREAD_PRIORITY_NORMAL }) };
}

impl Prebuild {
    fn start(f: ::native::exec::PipeFactory) -> Prebuild {
        let n = std::env::var("DS_NATIVE_PREBUILD_WORKERS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or_else(|| (std::thread::available_parallelism().map_or(8, |n| n.get()) / 4).clamp(2, 6));
        // (The background's jobs on `bg_max` workers at most, the others kept for the look-ahead's:
        // with every worker on a variant's ~0.4 s compile, its jobs built in 1-9 ms waited 0.4-1 s
        // in the queue, 329 waits for 21.5 s of a new player's walk, run -223540.
        // `DS_NATIVE_PREBUILD_BACKGROUND=<n>`: n.)
        let bg_max = std::env::var("DS_NATIVE_PREBUILD_BACKGROUND").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(n.saturating_sub(2)).clamp(1, n.max(1));
        let bg = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (tx, rx) = std::sync::mpsc::channel::<(PreKey, PreJob)>();
        let (tx_prep, prx) = std::sync::mpsc::channel::<(PreKey, PreJob)>();
        let rx = std::sync::Arc::new(parking_lot::Mutex::new(rx));
        let prx = std::sync::Arc::new(parking_lot::Mutex::new(prx));
        let claimed: std::sync::Arc<parking_lot::Mutex<HashSet<PreKey>>> = Default::default();
        let done: std::sync::Arc<(parking_lot::Mutex<HashMap<PreKey, PreOut>>, parking_lot::Condvar)> = std::sync::Arc::new((parking_lot::Mutex::new(HashMap::new()), parking_lot::Condvar::new()));
        let low: std::sync::Arc<parking_lot::Mutex<HashMap<PreKey, usize>>> = Default::default();
        for k in 0..n {
            let (rx, prx, claimed, done, f, bg, low) = (rx.clone(), prx.clone(), claimed.clone(), done.clone(), f.clone(), bg.clone(), low.clone());
            let _ = std::thread::Builder::new().name(format!("native-prebuild{k}")).spawn(move || {
                use windows_sys::Win32::System::Threading::{GetCurrentThreadId, OpenThread, THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION};
                // SAFETY: a handle to this thread, kept for its life (`take` raises its priority).
                let me = unsafe { OpenThread(THREAD_SET_INFORMATION | THREAD_QUERY_INFORMATION, 0, GetCurrentThreadId()) } as usize;
                // (The counter's rate measured here, not inside a build's timing.)
                let _ = crate::gpu::threadcpu::tsc_hz();
                loop {
                    // (The look-ahead's jobs first, the background's when none waits and fewer than
                    // `bg_max` workers have one.)
                    let job = match rx.lock().try_recv() {
                        Ok(j) => Some(j),
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => return,
                        Err(std::sync::mpsc::TryRecvError::Empty) => None,
                    };
                    let (job, background) = match job {
                        Some(j) => (j, false),
                        None => {
                            let took = if bg.fetch_add(1, Ordering::AcqRel) < bg_max { prx.lock().try_recv().ok() } else { None };
                            match took {
                                Some(j) => (j, true),
                                None => {
                                    bg.fetch_sub(1, Ordering::AcqRel);
                                    match rx.lock().recv_timeout(Duration::from_millis(20)) {
                                        Ok(j) => (j, false),
                                        Err(RecvTimeoutError::Timeout) => continue,
                                        Err(RecvTimeoutError::Disconnected) => return,
                                    }
                                }
                            }
                        }
                    };
                    let (key, job) = job;
                    // (A job claimed when a worker begins it, not when it is queued: one the executor
                    // reached first and made itself (`take`), or queued twice (a kept variant the
                    // look-ahead queued too), is passed over. Claimed when queued, a job built in 0-1 ms
                    // waited 40-66 ms at its use behind the queue, run -001644.)
                    if !claimed.lock().insert(key) {
                        if background {
                            bg.fetch_sub(1, Ordering::AcqRel);
                        }
                        continue;
                    }
                    // (A background job's compile below normal priority, the game's threads first: a
                    // kept variant is not needed within frames, the look-ahead's jobs are. The
                    // executor waiting for one raises it back, `take`.)
                    set_priority(background);
                    if background && me != 0 {
                        low.lock().insert(key, me);
                    }
                    // (The build's CPU time beside its wall time: a build from the store's record
                    // took 9-102 ms at first visits where the store's part averages ~1.5 ms.)
                    let (c0, w0) = (crate::gpu::threadcpu::own_cycles(), Instant::now());
                    let mut r = match job {
                        PreJob::Cs(prog, spec) => PreOut::Cs(::native::exec::build_compute(&f, prog.hash, &prog.insts, &prog.plan, &spec)),
                        PreJob::Gfx(j) => PreOut::Gfx(::native::exec::build_gfx(&f, j.vs.hash, j.ps.as_ref().map_or(0, |x| x.0.hash), (&j.vs.insts, &j.vs.plan, &j.vspec), j.ps.as_ref().map(|(p, s)| (&p.insts[..], &p.plan, s)), &j.desc)),
                        PreJob::Prep(v, part) => build_prepared(&f, &v, part),
                    };
                    let wall = w0.elapsed();
                    let cpu = Duration::from_secs_f64(crate::gpu::threadcpu::ms(crate::gpu::threadcpu::own_cycles().wrapping_sub(c0)) / 1e3);
                    let tr = match &mut r {
                        PreOut::Cs(Ok(b)) => {
                            b.cpu_in = cpu;
                            b.translated_in
                        }
                        PreOut::Gfx(Ok(b)) => {
                            b.cpu_in = cpu;
                            b.translated_in
                        }
                        _ => Duration::ZERO,
                    };
                    if !background && wall >= Duration::from_millis(20) {
                        static SLOW: AtomicU64 = AtomicU64::new(0);
                        if SLOW.fetch_add(1, Ordering::Relaxed) < 80 {
                            crate::info!("native exec: a worker's build for the look-ahead took {:.1} ms: its translation {:.1} ms, the thread's CPU time {:.1} ms ({} of the background's jobs running)", wall.as_secs_f64() * 1e3, tr.as_secs_f64() * 1e3, cpu.as_secs_f64() * 1e3, bg.load(Ordering::Relaxed));
                        }
                    }
                    if background {
                        low.lock().remove(&key);
                        bg.fetch_sub(1, Ordering::AcqRel);
                    }
                    let (m, cv) = &*done;
                    m.lock().insert(key, r);
                    cv.notify_all();
                }
            });
        }
        crate::info!("native exec: compute{} pipelines built ahead of their first use on {n} workers, the background's on {bg_max} at most (DS_NATIVE_PREBUILD)", if prebuild_gfx_on() { " and graphics" } else { "" });
        Prebuild { tx, tx_prep, done, claimed, inflight: HashSet::new(), front: HashSet::new(), back: HashSet::new(), prep_keys: HashSet::new(), prep_taken: 0, low, raised: 0, seen: HashSet::new(), seen_pairs: HashSet::new(), last_pair: (0, 0), seen_shapes: HashSet::new(), last_shape: 0, began: HashMap::new(), unbegun: None }
    }

    /// Whether the look-ahead (`by` 0) or the queued work at a miss (1) should queue `key` for the
    /// workers now (`tx`), or a variant for the background (3, `tx_prep`): not begun by a worker
    /// nor queued there before (a kept variant still queued below is queued again here, the
    /// worker that begins one of the two passing the other over). (`start` makes the workers.)
    fn begin(&mut self, key: PreKey, by: u8) -> bool {
        self.inflight.insert(key);
        if self.claimed.lock().contains(&key) {
            return false;
        }
        let queued = if by == 3 { &mut self.back } else { &mut self.front };
        if !queued.insert(key) {
            return false;
        }
        self.began.insert(key, (Instant::now(), by));
        true
    }

    /// The pipeline built for `key`, waiting for it while it is being built; None when none was
    /// queued, or its job was still queued, not begun by a worker (the caller makes it, the job
    /// passed over: `unbegun`).
    fn take(&mut self, key: &PreKey) -> Option<(PreOut, Duration)> {
        self.unbegun = None;
        if !self.inflight.contains(key) {
            return None;
        }
        if self.claimed.lock().insert(*key) {
            self.inflight.remove(key);
            self.prep_keys.remove(key);
            self.front.remove(key);
            self.back.remove(key);
            let (at, by) = self.began.remove(key).unwrap_or((Instant::now(), 2));
            self.unbegun = Some((at.elapsed(), by));
            return None;
        }
        let t = Instant::now();
        if let Some(&h) = self.low.lock().get(key) {
            use windows_sys::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_NORMAL};
            // SAFETY: the handle of a worker, open for the run.
            unsafe { SetThreadPriority(h as windows_sys::Win32::Foundation::HANDLE, THREAD_PRIORITY_NORMAL) };
            self.raised += 1;
        }
        let (m, cv) = &*self.done;
        let mut g = m.lock();
        loop {
            if let Some(r) = g.remove(key) {
                self.inflight.remove(key);
                self.front.remove(key);
                self.back.remove(key);
                self.began.remove(key);
                if self.prep_keys.remove(key) && !matches!(r, PreOut::Missing) {
                    self.prep_taken += 1;
                }
                return Some((r, t.elapsed()));
            }
            if t.elapsed() > Duration::from_secs(60) {
                return None;
            }
            cv.wait_for(&mut g, Duration::from_millis(50));
        }
    }
}

/// Alone mode: main's reaper woken by the executor (`gpu::exec::alone_reap_tick`): its cache
/// evicts and frees what no native image stands on. `DS_NATIVE_MAIN_REAPER=0`: never (as before
/// 2026-11-30: main's cache only grew).
fn main_reaper_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MAIN_REAPER").ok().as_deref() != Some("0"))
}

/// The runs (first word, words) of the `n` words at `a` that have a byte in `set` and do not start
/// inside a T# of `tsharps` (32 bytes each): `Front::own_loads`' words this frame's work wrote,
/// found from the set's intervals over the range. Each word was looked up in the set alone before
/// (two ordered-map lookups a word of every load of both stages of every draw: `own_loads` ~13% of
/// the walk's thread in section 1's heavy view, run -154320).
fn written_word_runs(set: &Pages, a: u64, n: u32, tsharps: &[u64], out: &mut Vec<(u32, u32)>) {
    out.clear();
    if n == 0 {
        return;
    }
    let end = a + 4 * n as u64;
    let in_tsharp = |k: u32| {
        let x = a + 4 * k as u64;
        tsharps.iter().any(|&t| t <= x && x < t + 32)
    };
    for (s, e) in set.within(a, end) {
        // (The words with a byte in [s, e), less those that start in a T#.)
        let k1 = ((e - a).div_ceil(4)).min(n as u64) as u32;
        let mut k = ((s - a) / 4) as u32;
        while k < k1 {
            if in_tsharp(k) {
                k += 1;
                continue;
            }
            let start = k;
            while k < k1 && !in_tsharp(k) {
                k += 1;
            }
            // (Joined to the run before where they touch: the runs are maximal.)
            match out.last_mut() {
                Some(r) if r.0 + r.1 >= start => r.1 = (r.0 + r.1).max(k) - r.0,
                _ => out.push((start, k - start)),
            }
        }
    }
}

/// The fill kernel (not in the game's shader library): each thread stores its user data s4-s7
/// through the V# in s0-s3 at its index (`v_lshl_add_u32 v4, s8, 6, v0`, four `v_mov_b32` from
/// s4-s7, `buffer_store_format_xyzw`): the game clears its frame's transient memory with it, 15-18
/// MiB at a time (NATIVE-FINDINGS.md 2026-11-28 ~19:15).
const FILL_KERNEL: u64 = 0xd5c64cacc06f6307;

/// The element a fill kernel stores at each index (`FILL_KERNEL`): its four values packed by its
/// V#'s format as the hardware's typed store packs them, `size` bytes every `stride` bytes from
/// `base` (the V#'s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FillElement {
    base: u64,
    bytes: [u8; 16],
    size: u8,
    stride: u32,
}

impl FillElement {
    /// The bytes of every texel of `t` bytes in the memory it fills, when they are all alike: the
    /// element repeated (a texel of whole elements), or the one piece it repeats (elements of
    /// whole texels). None when the elements leave gaps or the texels differ.
    fn texel(&self, t: usize) -> Option<Vec<u8>> {
        let s = self.size as usize;
        if t == 0 || s == 0 || self.stride as usize != s {
            return None;
        }
        let e = &self.bytes[..s];
        if t % s == 0 {
            Some(e.repeat(t / s))
        } else if s % t == 0 {
            let first = &e[..t];
            e.chunks(t).all(|c| c == first).then(|| first.to_vec())
        } else {
            None
        }
    }
}

/// A fill kernel's element from its user data (the V# in s0-s3, the values in s4-s7): None for a
/// format the packing does not cover (block, 11- and 10-bit floats, over 16 bytes).
fn fill_element(user: &[u32]) -> Option<FillElement> {
    let v = crate::gpu::desc::Vsharp::decode(&user[0..4]);
    let fm = rdna::format::gfx10(v.format as u16).filter(|f| !f.block && f.components() > 0)?;
    let size = fm.bytes();
    if size == 0 || size > 16 {
        return None;
    }
    let mut bits: u128 = 0;
    let mut at = 0u32;
    for (c, &w) in fm.bits.iter().enumerate() {
        let w = w as u32;
        if w == 0 {
            break;
        }
        let raw = pack_component(user[4 + c], w, fm.num)? as u128;
        bits |= (raw & ((1u128 << w) - 1)) << at;
        at += w;
    }
    Some(FillElement { base: v.base, bytes: bits.to_le_bytes(), size: size as u8, stride: if v.stride == 0 { size } else { v.stride } })
}

/// A register value as a typed store writes one component of `w` bits (the translator's
/// `pack_component` on the host): normalized formats clamp and round to even (NaN to 0), scaled
/// ones convert, integers keep their low bits, floats are 32 or 16 bits.
fn pack_component(v: u32, w: u32, num: rdna::format::Num) -> Option<u32> {
    use rdna::format::Num;
    let mask = if w >= 32 { u32::MAX } else { (1u32 << w) - 1 };
    let x = f32::from_bits(v);
    let r = match num {
        Num::Unorm | Num::Srgb => (if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) } * mask as f32).round_ties_even() as u32,
        Num::Snorm => ((if x.is_nan() { 0.0 } else { x.clamp(-1.0, 1.0) } * ((1u64 << (w - 1)) - 1) as f32).round_ties_even() as i32) as u32,
        Num::Uscaled => x as u32,
        Num::Sscaled => (x as i32) as u32,
        Num::Uint | Num::Sint => v,
        Num::Float => match w {
            32 => v,
            16 => f32_to_f16(x) as u32,
            _ => return None,
        },
    };
    Some(r & mask)
}

/// An f32 as a half's bits, rounded to the nearest even (NaN kept quiet, overflow to infinity).
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    let round = |h: u32, rem: u32, half: u32| if rem > half || (rem == half && h & 1 == 1) { h + 1 } else { h };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        return sign | round(m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1)) as u16;
    }
    sign | round(((e as u32) << 10) | (man >> 13), man & 0x1FFF, 0x1000) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    f32::from_bits(if exp == 0 {
        if man == 0 {
            sign
        } else {
            let (mut e, mut m) = (113u32, man);
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    })
}

enum TexelClear {
    Color(ash::vk::ClearColorValue),
    Depth(f32),
}

/// The clear value that writes a texel's bytes, for the formats whose clears give them back
/// exactly (floats, integers, unsigned normalized, the packed float and 10-bit formats, depth);
/// None for the others (sRGB, signed normalized, block formats).
fn texel_clear(f: ash::vk::Format, p: &[u8]) -> Option<TexelClear> {
    use ash::vk::Format as F;
    let u16s = |i: usize| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]);
    let u32s = |i: usize| u32::from_le_bytes([p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]]);
    let fl = |v: [f32; 4]| Some(TexelClear::Color(ash::vk::ClearColorValue { float32: v }));
    let ui = |v: [u32; 4]| Some(TexelClear::Color(ash::vk::ClearColorValue { uint32: v }));
    let si = |v: [i32; 4]| Some(TexelClear::Color(ash::vk::ClearColorValue { int32: v }));
    let h = |i: usize| f16_to_f32(u16s(i));
    let f11 = |v: u32, mb: u32| -> f32 {
        let (e, m) = ((v >> mb) & 0x1F, v & ((1 << mb) - 1));
        let frac = m as f32 / (1u32 << mb) as f32;
        match e {
            0 => frac * 2f32.powi(-14),
            0x1F => {
                if m == 0 {
                    f32::INFINITY
                } else {
                    f32::NAN
                }
            }
            _ => (1.0 + frac) * 2f32.powi(e as i32 - 15),
        }
    };
    match f {
        F::R16G16B16A16_SFLOAT if p.len() == 8 => fl([h(0), h(1), h(2), h(3)]),
        F::R16G16_SFLOAT if p.len() == 4 => fl([h(0), h(1), 0.0, 0.0]),
        F::R16_SFLOAT if p.len() == 2 => fl([h(0), 0.0, 0.0, 0.0]),
        F::R32G32B32A32_SFLOAT if p.len() == 16 => fl([0, 1, 2, 3].map(|i| f32::from_bits(u32s(i)))),
        F::R32G32_SFLOAT if p.len() == 8 => fl([f32::from_bits(u32s(0)), f32::from_bits(u32s(1)), 0.0, 0.0]),
        F::R32_SFLOAT if p.len() == 4 => fl([f32::from_bits(u32s(0)), 0.0, 0.0, 0.0]),
        F::R32G32B32A32_UINT if p.len() == 16 => ui([0, 1, 2, 3].map(u32s)),
        F::R32G32_UINT if p.len() == 8 => ui([u32s(0), u32s(1), 0, 0]),
        F::R32_UINT if p.len() == 4 => ui([u32s(0), 0, 0, 0]),
        F::R32G32B32A32_SINT if p.len() == 16 => si([0, 1, 2, 3].map(|i| u32s(i) as i32)),
        F::R32G32_SINT if p.len() == 8 => si([u32s(0) as i32, u32s(1) as i32, 0, 0]),
        F::R32_SINT if p.len() == 4 => si([u32s(0) as i32, 0, 0, 0]),
        F::R16G16B16A16_UINT if p.len() == 8 => ui([0, 1, 2, 3].map(|i| u16s(i) as u32)),
        F::R16G16_UINT if p.len() == 4 => ui([u16s(0) as u32, u16s(1) as u32, 0, 0]),
        F::R16_UINT if p.len() == 2 => ui([u16s(0) as u32, 0, 0, 0]),
        F::R16G16B16A16_SINT if p.len() == 8 => si([0, 1, 2, 3].map(|i| u16s(i) as i16 as i32)),
        F::R16G16_SINT if p.len() == 4 => si([u16s(0) as i16 as i32, u16s(1) as i16 as i32, 0, 0]),
        F::R16_SINT if p.len() == 2 => si([u16s(0) as i16 as i32, 0, 0, 0]),
        F::R8G8B8A8_UINT if p.len() == 4 => ui([p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32]),
        F::R8G8_UINT if p.len() == 2 => ui([p[0] as u32, p[1] as u32, 0, 0]),
        F::R8_UINT if p.len() == 1 => ui([p[0] as u32, 0, 0, 0]),
        F::R8G8B8A8_UNORM if p.len() == 4 => fl([p[0], p[1], p[2], p[3]].map(|b| b as f32 / 255.0)),
        F::B8G8R8A8_UNORM if p.len() == 4 => fl([p[2], p[1], p[0], p[3]].map(|b| b as f32 / 255.0)),
        F::R8G8_UNORM if p.len() == 2 => fl([p[0] as f32 / 255.0, p[1] as f32 / 255.0, 0.0, 0.0]),
        F::R8_UNORM if p.len() == 1 => fl([p[0] as f32 / 255.0, 0.0, 0.0, 0.0]),
        F::R16G16B16A16_UNORM if p.len() == 8 => fl([0, 1, 2, 3].map(|i| u16s(i) as f32 / 65535.0)),
        F::R16G16_UNORM if p.len() == 4 => fl([u16s(0) as f32 / 65535.0, u16s(1) as f32 / 65535.0, 0.0, 0.0]),
        F::R16_UNORM if p.len() == 2 => fl([u16s(0) as f32 / 65535.0, 0.0, 0.0, 0.0]),
        F::A2B10G10R10_UNORM_PACK32 if p.len() == 4 => {
            let v = u32s(0);
            fl([(v & 1023) as f32 / 1023.0, ((v >> 10) & 1023) as f32 / 1023.0, ((v >> 20) & 1023) as f32 / 1023.0, (v >> 30) as f32 / 3.0])
        }
        F::B10G11R11_UFLOAT_PACK32 if p.len() == 4 => {
            let v = u32s(0);
            fl([f11(v & 0x7FF, 6), f11((v >> 11) & 0x7FF, 6), f11(v >> 22, 5), 1.0])
        }
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT if p.len() == 4 => Some(TexelClear::Depth(f32::from_bits(u32s(0)))),
        F::D16_UNORM | F::D16_UNORM_S8_UINT if p.len() == 2 => Some(TexelClear::Depth(u16s(0) as f32 / 65535.0)),
        _ => None,
    }
}

/// The fill kernel's dispatches, once for each V# format, stride and values met (the first 40).
fn fill_log(user: &[u32], el: Option<&FillElement>, groups: Groups) {
    static SEEN: parking_lot::Mutex<Option<HashSet<(u32, u32, [u32; 4])>>> = parking_lot::Mutex::new(None);
    if user.len() < 8 {
        return;
    }
    let v = crate::gpu::desc::Vsharp::decode(&user[0..4]);
    let key = (v.format as u32, v.stride, [user[4], user[5], user[6], user[7]]);
    let mut g = SEEN.lock();
    let seen = g.get_or_insert_with(HashSet::new);
    if seen.len() >= 40 || !seen.insert(key) {
        return;
    }
    let name = rdna::format::gfx10(v.format as u16).map_or("?", |f| f.name);
    crate::info!("native exec: the fill kernel at {:#x}: V# format {} ({name}), stride {}, {} records; values {:08x?}; groups {}; its element {}", v.base, v.format, v.stride, v.num_records, &user[4..8], match groups { Groups::Direct(g) => format!("{g:?}"), _ => "indirect".into() }, match el { Some(e) => format!("{:02x?} ({} bytes)", &e.bytes[..e.size as usize], e.size), None => "not packed (its format)".into() });
}

/// A fill kernel's fill left out over an image (`image_fill_color`): the first 30 logged.
fn fill_skip_log(k: &crate::gpu::images::ImageKey, el: &FillElement, why: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 30 {
        crate::warn!("native exec: a fill kernel's fill over {:#x} {}x{}x{} {:?} left out: {why} (an element of {} bytes {:02x?}, stride {})", k.base, k.width, k.height, k.layers, k.format, el.size, &el.bytes[..el.size as usize], el.stride);
    }
}

/// `DS_NATIVE_EXEC_COND_LOG=<n>` (diagnosis): the COND_EXEC words of every n-th flip
/// (`Run::cond_log_tick`); 0 (default): off.
fn cond_log_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_COND_LOG").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `DS_NATIVE_TAINT_ORIGINS=1` (diagnosis): the origin of every tainted 64 KiB chunk kept, for the
/// taint report's roots (`Front::origin_of`, `taint_report`). Off by default: the taint itself (the
/// work left out for reading left-out work's results) does not need them, and a tainted dispatch
/// names ranges of up to hundreds of MiB, thousands of hash inserts each: ~14% of the walk's thread
/// across the 1-1 walk, ~19% with the left-out work's own (run -155753).
fn taint_origins() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_TAINT_ORIGINS").ok().as_deref() == Some("1"))
}

fn merged_takes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_MERGED_TAKES").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_TAKE_DEDUPE` (on; 0 off): a take range the walk met already in the stretch being
/// listed (`Front::take_seen`) is not listed again. The stretch's ranges are sorted and joined at
/// its end (`Front::flush_takes`), the sort ~10% of the walk's busy time at the level load (run
/// -124805), and most ranges are the same buffers met by draw after draw.
fn take_dedupe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_TAKE_DEDUPE").ok().as_deref() != Some("0"))
}

/// The takes' clock: the walk stamps each `Op::Take` with its value as it lists the command (the
/// title's writes for it are done by then), each look of a window advances it and keeps its new
/// value, and a passed wait advances it too (what the wait's producer wrote is done by then). A
/// window is looked at again only when its last look is not later than both the command's stamp
/// and the last passed wait: the CPU's writes the command may read are then all in sight. Before,
/// every submission's end and every wait made every window be looked at again: ~10,000 looks a
/// heavy flip, 11% of the executor's thread in the system call (run -224612).
static LOOK_CLOCK: AtomicU64 = AtomicU64::new(0);

/// The takes' look clock now (`shadow::CUR_H`).
pub(super) fn look_clock() -> u64 {
    LOOK_CLOCK.load(Ordering::SeqCst)
}

/// A take window's look under way on the look thread (`Looks::looked`), and one under way on the
/// executor.
const LOOKING: u64 = u64::MAX;
const LOOKING_EXEC: u64 = u64::MAX - 1;

/// The takes' state the executor and the look thread share (`look_thread_on`), over the map's
/// window [`MARKS_BASE`, +`MARK_SPAN_BYTES`).
struct Looks {
    /// Each take window's last look (`look_shift` pages): `LOOK_CLOCK` when it was claimed, before
    /// its write watch was reset (0: never looked at); `LOOKING` or `LOOKING_EXEC` while a look of
    /// it is under way. A window is claimed by one taker at a time (a compare-exchange), and its
    /// clock kept only once the pages its look found are in `wdirty`.
    looked: Vec<AtomicU64>,
    /// A bit a page: the write watch's looks found it written and no take has copied it since.
    wdirty: Vec<AtomicU64>,
    /// Armed windows (`arm_on`): each window's executor flip (+1) when a look last found it written
    /// or first looked at it (0: never looked at), and the windows armed through the host by us (a
    /// bit each).
    quiet: Vec<AtomicU32>,
    armed: Vec<AtomicU64>,
}

fn looks() -> &'static Looks {
    static L: OnceLock<Looks> = OnceLock::new();
    L.get_or_init(|| {
        let pages = (rdna::kernels::MARK_SPAN_BYTES >> 12) as usize;
        let nwin = pages >> look_shift();
        Looks {
            looked: (0..nwin).map(|_| AtomicU64::new(0)).collect(),
            wdirty: (0..pages / 64).map(|_| AtomicU64::new(0)).collect(),
            quiet: (0..nwin).map(|_| AtomicU32::new(0)).collect(),
            armed: (0..nwin.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        }
    })
}

/// The pages of `pages` (sorted page numbers) within [w0, w1) marked written (`Looks::wdirty`), a
/// word at a time.
fn wdirty_mark(l: &Looks, pages: &[u64], w0: u64, w1: u64) {
    let base = MARKS_BASE >> 12;
    let (mut cur, mut m) = (usize::MAX, 0u64);
    for &p in pages {
        if p < w0 || p >= w1 {
            continue;
        }
        let i = (p - base) as usize;
        if i / 64 != cur {
            if m != 0 {
                l.wdirty[cur].fetch_or(m, Ordering::AcqRel);
            }
            (cur, m) = (i / 64, 0);
        }
        m |= 1 << (i % 64);
    }
    if m != 0 {
        l.wdirty[cur].fetch_or(m, Ordering::AcqRel);
    }
}

/// Every page of [p0, p1) (page numbers within the map's window) marked written: a look that could
/// not tell.
fn wdirty_all(l: &Looks, p0: u64, p1: u64) {
    let base = MARKS_BASE >> 12;
    let mut p = p0;
    while p < p1 {
        let i = (p - base) as usize;
        let (wi, bit) = (i / 64, i % 64);
        let n = (64 - bit as u64).min(p1 - p);
        let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << bit };
        l.wdirty[wi].fetch_or(m, Ordering::AcqRel);
        p += n;
    }
}

/// Whether page `p` is marked written (`Looks::wdirty`).
fn wdirty_bit(p: u64) -> bool {
    let i = p.wrapping_sub(MARKS_BASE >> 12) as usize;
    looks().wdirty.get(i / 64).is_some_and(|w| w.load(Ordering::Acquire) >> (i % 64) & 1 != 0)
}

/// The executor's flips (`Run::flips`), for the look thread's quiet flips (`Looks::quiet`), and
/// whether the armed windows were on at the executor's last flip (`Run::arm_was_on`).
static EXEC_FLIPS: AtomicU64 = AtomicU64::new(0);
static ARM_IS_ON: AtomicBool = AtomicBool::new(false);

/// `DS_NATIVE_LOOK_THREAD=0` (alone mode): the takes' looks of the write watch made by the executor
/// alone, as before 2026-12-03. Otherwise the walk hands each take's ranges and stamp to a thread
/// of their own as it lists the take (`look_ahead`), which claims the windows not looked at since
/// the stamp and looks at them by runs of neighbours ahead of the executor: when the executor gets
/// to the take it finds them looked at after its stamp, their pages in `Looks::wdirty`, and looks
/// only at those still due (a passed wait since raised the floor, `Run::look_floor`, or the look
/// thread had not got to them). The looks were the executor's largest single item at the level
/// load, ~5.3 ms a flip, ~13% of its thread (run -000859).
fn look_thread_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| alone() && std::env::var("DS_NATIVE_LOOK_THREAD").ok().as_deref() != Some("0"))
}

/// The look thread's counts so far: takes handed over, windows looked at, looks (runs), the time
/// it spent on the takes (ns), windows passed over as looked at after the stamp or under way,
/// looks that could not tell, armed windows left to the executor, pages found written.
static LOOK_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The look thread's host thread id (`guestprof`, `DS_PROFILE_EXEC=1`).
pub static LOOK_TID: AtomicU32 = AtomicU32::new(0);

/// How long the executor waits for a window's look under way on the look thread before it takes
/// the window over.
const LOOK_WAIT_MAX: Duration = Duration::from_millis(500);

/// The walk hands a take's ranges and stamp to the look thread (`look_thread_on`), started at the
/// first.
fn look_ahead(ranges: &[(u64, u64)], stamp: u64) {
    type Req = (Vec<(u64, u64)>, u64);
    static TX: OnceLock<parking_lot::Mutex<std::sync::mpsc::Sender<Req>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Req>();
        let _ = std::thread::Builder::new().name("native-look".into()).spawn(move || look_thread(rx));
        crate::info!("native exec: alone mode: the takes' looks of the write watch made ahead on a thread of their own as the walk lists each take (DS_NATIVE_LOOK_THREAD=0: by the executor alone)");
        parking_lot::Mutex::new(tx)
    });
    let _ = tx.lock().send((ranges.to_vec(), stamp));
}

/// `look_thread_on`'s thread: each take handed over (its ranges and stamp), its windows not looked
/// at since the stamp claimed in order and looked at by runs of neighbours (`look_run_ahead`).
/// Windows armed (`arm_on`, the executor's), under way elsewhere or looked at after the stamp are
/// passed over; it never waits for the executor.
fn look_thread(rx: std::sync::mpsc::Receiver<(Vec<(u64, u64)>, u64)>) {
    crate::thread::pin_native();
    LOOK_TID.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
    let l = looks();
    let sh = look_shift();
    let base = MARKS_BASE >> 12;
    let end = base + (rdna::kernels::MARK_SPAN_BYTES >> 12);
    let bw = base >> sh;
    let run_max = if look_runs() { LOOK_RUN_MAX } else { 1 };
    let mut wins: Vec<u64> = Vec::new();
    let mut run: Vec<(u64, u64)> = Vec::new();
    let mut found: Vec<u64> = Vec::new();
    while let Ok((ranges, stamp)) = rx.recv() {
        let t0 = Instant::now();
        LOOK_STATS[0].fetch_add(1, Ordering::Relaxed);
        wins.clear();
        for &(p0, p1) in &ranges {
            if p0 < base || p1 > end || p1 <= p0 {
                continue;
            }
            wins.extend((p0 >> sh)..=((p1 - 1) >> sh));
        }
        wins.sort_unstable();
        wins.dedup();
        run.clear();
        for k in 0..=wins.len() {
            let mut claimed = None;
            if let Some(&win) = wins.get(k) {
                let i = (win - bw) as usize;
                if l.armed[i / 64].load(Ordering::Relaxed) >> (i % 64) & 1 != 0 {
                    LOOK_STATS[6].fetch_add(1, Ordering::Relaxed);
                } else {
                    loop {
                        let v = l.looked[i].load(Ordering::Acquire);
                        if v >= LOOKING_EXEC || v > stamp {
                            LOOK_STATS[4].fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                        let c = LOOK_CLOCK.fetch_add(1, Ordering::SeqCst) + 1;
                        if l.looked[i].compare_exchange(v, LOOKING, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                            claimed = Some((win, c));
                            break;
                        }
                    }
                }
            }
            let joins = claimed.is_some_and(|(win, _)| run.last().is_none_or(|&(lw, _)| lw + 1 == win) && run.len() < run_max);
            if !joins && !run.is_empty() {
                look_run_ahead(l, &run, &mut found);
                run.clear();
            }
            if let Some(cw) = claimed {
                run.push(cw);
            }
        }
        LOOK_STATS[3].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The look thread's look of a run of neighbouring windows it claimed ((window, clock) each): the
/// pages found written marked in `Looks::wdirty` (all of them when the write watch cannot tell),
/// the windows' quiet flips kept (`Run::note_look`'s), then their clocks.
fn look_run_ahead(l: &Looks, run: &[(u64, u64)], found: &mut Vec<u64>) {
    let sh = look_shift();
    let bw = (MARKS_BASE >> 12) >> sh;
    let (w0, w1) = (run[0].0 << sh, (run[run.len() - 1].0 + 1) << sh);
    found.clear();
    if super::ww::dirty(w0, w1, found) {
        wdirty_mark(l, found, w0, w1);
        LOOK_STATS[7].fetch_add(found.len() as u64, Ordering::Relaxed);
        if ARM_IS_ON.load(Ordering::Relaxed) {
            let now = EXEC_FLIPS.load(Ordering::Relaxed) as u32 + 1;
            for &(win, _) in run {
                let (q0, q1) = (win << sh, (win + 1) << sh);
                let k = found.partition_point(|&p| p < q0);
                let hit = k < found.len() && found[k] < q1;
                let q = &l.quiet[(win - bw) as usize];
                if hit || q.load(Ordering::Relaxed) == 0 {
                    q.store(now, Ordering::Relaxed);
                }
            }
        }
    } else {
        wdirty_all(l, w0, w1);
        LOOK_STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    for &(win, c) in run {
        // (Kept only while still ours: the executor takes a window over after `LOOK_WAIT_MAX`.)
        let _ = l.looked[(win - bw) as usize].compare_exchange(LOOKING, c, Ordering::AcqRel, Ordering::Acquire);
    }
    LOOK_STATS[1].fetch_add(run.len() as u64, Ordering::Relaxed);
    LOOK_STATS[2].fetch_add(1, Ordering::Relaxed);
}

/// Pages a chunk of the takes' copy clocks holds (`Run::copied_at`): 16 MiB of the window.
const COPY_CHUNK: usize = 4096;
/// The write-backs' landings stamped a block of 1 << LANDED_SHIFT pages (64 KiB) at a time
/// (`Run::landed_at`).
const LANDED_SHIFT: u64 = 4;

/// `native set loadfilter 0|1` (A/B): records' load words read again from guest memory only on pages
/// the takes copied after the title handed the submission over (`Run::loads_changed`); 0: every
/// load read again. Off by default (`DS_NATIVE_EXEC_LOAD_FILTER=1` on): standing at Sec01's start it
/// gained 5.4% but drew the courtyard's walls, a tree and a cart missing or misplaced (run -225148):
/// words also change where the GPU's write-backs land, which the write watch does not see. With
/// the landings stamped a 64 KiB block at a time (`stamp_landed`) the picture is right and the
/// gain +0.9% over six pairs (run -232739, NATIVE-TRIED.md).
pub static AB_LOAD_FILTER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn load_filter() -> bool {
    ::native::exec::ab(&AB_LOAD_FILTER, || std::env::var("DS_NATIVE_EXEC_LOAD_FILTER").ok().as_deref() == Some("1"))
}

/// `native set rereadcpu 0|1` (A/B; core system 2): records' load words read again from guest
/// memory at the command where the takes copied their pages after the submission's hand-over (the
/// CPU wrote there after the walk read them). Off by default (`DS_NATIVE_REREAD_CPU=1` on): only
/// the loads where a GPU write-back landed after the hand-over are read again (`Run::loads_changed`),
/// the rest keep the walk's words. The CPU changed no record word after the take's last look
/// (`DS_NATIVE_LATE_WORDS=1`, NATIVE-FINDINGS.md 2026-12-02), the words that changed were a block
/// the CPU zeroed as freed after the walk (the walk's words the right ones), and reading every load
/// again was ~6% of the executor's thread at the level load (run -155750).
pub static AB_REREAD_CPU: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn reread_cpu() -> bool {
    ::native::exec::ab(&AB_REREAD_CPU, || std::env::var("DS_NATIVE_REREAD_CPU").ok().as_deref() == Some("1"))
}

/// The write-backs' landings stamped (`Run::stamp_landed`) wherever the records' load words are read
/// again by them (`Run::loads_changed` with `reread_cpu` off). From a5b43e51 (2026-12-02) to
/// 2026-12-03 they were stamped only with `load_filter` on, which is off by default: no load word was
/// read again where a GPU write-back landed on its page after the hand-over. `DS_NATIVE_LANDED=0`
/// (diagnosis): as then.
fn landed_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !reread_cpu() && *ON.get_or_init(|| std::env::var("DS_NATIVE_LANDED").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_LOADS_FOOT=0` (A/B; core system 2): a record's load words checked at its command load
/// by load (`Run::mirror_split`, `Run::loads_changed`), as before 2026-12-03. Otherwise its pages,
/// gathered into up to three ranges, are checked once each first (`Run::loads_clean`), and only a
/// record with a page GPU work wrote that guest memory does not hold yet, or one a write-back landed
/// on after its hand-over, is checked load by load. Those checks were ~10% of the executor's thread
/// at the level load (run -215126's profile). Off with the diagnoses that read every record's loads.
fn loads_foot() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !reread_cpu() && *ON.get_or_init(|| std::env::var("DS_NATIVE_LOADS_FOOT").ok().as_deref() != Some("0") && !late_words_on() && gpu_loads_check() == 0 && loads_watch() == 0)
}

/// `DS_NATIVE_LATE_WORDS=1` (diagnosis for the GPU loads, core system 2): a record's load words
/// that guest memory holds otherwise at the command's execution than the walk read them, sorted
/// by why: a GPU write-back landed on their pages after the submission's hand-over, or the CPU
/// wrote them; and of the CPU's, whether the write watch still marks a page of theirs (written
/// after the take's last look at its window: what a load read on the GPU from the mirror misses).
/// Counted by engine allocator every 600 flips, the first 60 of the last kind logged. Every load
/// not taken from the mirror is compared (before `Run::loads_changed`'s filter, since 2026-12-04),
/// so a changed word the landed stamps miss shows as the CPU's.
fn late_words_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LATE_WORDS").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_GPU_LOADS_CHECK=<n>` (diagnosis for the GPU loads, core system 2): every n-th
/// command with loads read on the GPU (`Sources::gpu`), guest memory's words of each load captured
/// at the command (pages the GPU wrote and guest memory does not hold yet passed over) and the
/// mirror's read by a probe after it, compared once the GPU is done (`Run::poll_probes`): where the
/// mirror a GPU load reads differs from what the records' path reads from guest memory.
fn gpu_loads_check() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_GPU_LOADS_CHECK").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// `DS_NATIVE_BATCH_CENSUS=1` (diagnosis, NATIVE-DESIGN.md 8.3's census at the walk): each draw
/// against the draw before it in the same stretch (nothing but takes and uploads between them)
/// when both have the same state (programs, pipeline description, targets, dynamic state, the
/// draw's kind and an indirect draw's stride): how many of their stages' user words and record
/// words differ, whether the images, buffer ranges and loads the walk resolved are at the same
/// addresses, the loads' addresses all one delta on, an indirect draw's arguments one stride on.
/// Every 600 flips, with the program pairs that have the most such draws.
fn batch_census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BATCH_CENSUS").ok().as_deref() == Some("1"))
}

/// Core system 3's first form (NATIVE-DESIGN.md 8.3): a draw that is the one before it again but
/// for its indirect record, laid one stride past that draw's records, joins its op as one record
/// more (`Front::join_draw`): one multi-draw for the run. `DS_NATIVE_DRAW_RUNS=0` off.
fn draw_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_DRAW_RUNS").ok().as_deref() != Some("0"))
}

/// The most records a joined draw takes (`Front::join_draw`).
const DRAW_RUN_MAX: u32 = 4096;

/// Two draws' plans alike but for their arguments and the bytes those read (`Front::join_draw`):
/// the pipeline's state, the dynamic state bit for bit, the targets, the indices.
fn plan_same_but_args(a: &super::draws::Plan, b: &super::draws::Plan) -> bool {
    a.indices == b.indices && a.base_instance == b.base_instance && (std::sync::Arc::ptr_eq(&a.st, &b.st) || super::draws::state_same(&a.st, &b.st))
}

/// `batch_census`: a draw as the next one is compared with it (vertex and pixel stage).
#[derive(Default, Clone)]
struct BcDraw {
    key: u64,
    subs: u64,
    ops_at: usize,
    user: [Vec<u32>; 2],
    rec: [Vec<u32>; 2],
    images: [Vec<u64>; 2],
    ranges: [Vec<(u64, u64)>; 2],
    loads: [Vec<u64>; 2],
    args: Option<(u64, u32)>,
}

/// `batch_census`: a draw's state as one key.
fn bc_key(vs: u64, ps: u64, plan: &super::draws::Plan) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (vs, ps).hash(&mut h);
    plan.desc.hash(&mut h);
    plan.colors.hash(&mut h);
    plan.depth.hash(&mut h);
    plan.extent.hash(&mut h);
    let d = &plan.dynamic;
    [d.viewport.x, d.viewport.y, d.viewport.width, d.viewport.height, d.viewport.min_depth, d.viewport.max_depth].map(f32::to_bits).hash(&mut h);
    (d.scissor.offset.x, d.scissor.offset.y, d.scissor.extent.width, d.scissor.extent.height).hash(&mut h);
    (d.cull.as_raw(), d.front.as_raw(), d.topology.as_raw(), d.restart, d.z_test, d.z_write, d.z_op.as_raw(), d.s_test).hash(&mut h);
    for x in &d.stencil {
        (x.0.as_raw(), x.1.as_raw(), x.2.as_raw(), x.3.as_raw(), x.4, x.5, x.6).hash(&mut h);
    }
    d.bias.map(|b| (b.0.to_bits(), b.1.to_bits(), b.2.to_bits())).hash(&mut h);
    d.blend_constants.map(f32::to_bits).hash(&mut h);
    match plan.args {
        ::native::exec::DrawArgs::Direct { .. } => 0u32.hash(&mut h),
        ::native::exec::DrawArgs::Indexed { ty, .. } => (1u32, ty.as_raw()).hash(&mut h),
        ::native::exec::DrawArgs::Indirect { stride, count, index, .. } => (2u32, stride, count.is_some(), index.map(|x| x.1.as_raw())).hash(&mut h),
    }
    h.finish()
}

/// The takes' stamp (`LOOK_CLOCK`): the clock when the walk began the submission, or passed its
/// last wait, not when it closed the stretch. The title's writes for a submission's commands are
/// done when it hands the submission over (after a wait, when the walk reads the wait's label), so
/// a look after that point is fresh for every stretch of it: a large submission's parts
/// (`stream_ops`) each looked at the same windows again, ~3,400 looks a heavy flip, ~13% of the
/// executor's thread in the system call (run -062400). `DS_NATIVE_ALONE_TAKE_STAMP=stretch`
/// (diagnosis): stamped as the stretch closes, as before.
fn take_stamp_sub() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_TAKE_STAMP").ok().as_deref() != Some("stretch"))
}

/// `DS_NATIVE_ALONE_LOOK_EVERY_END=1` (diagnosis): every submission's end makes every window be
/// looked at again, as before `LOOK_CLOCK`.
fn look_every_end() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_LOOK_EVERY_END").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_ALONE_CHANNEL_WATCH=<hex base>+<hex base>...` (diagnosis): at every 10th flip, and
/// at every flip once one went wrong, the executor's half-float RGBA images at those bases read back
/// (their first level): each channel's largest finite value and mean logged; the first time a blue
/// passes 50 a frame dump is asked for (the bloom's blue in some runs).
fn channel_watch() -> &'static [u64] {
    static B: OnceLock<Vec<u64>> = OnceLock::new();
    B.get_or_init(|| std::env::var("DS_NATIVE_ALONE_CHANNEL_WATCH").unwrap_or_default().split(['+', ',']).filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()).collect())
}

/// A half float's value.
fn half_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
    let v = match e {
        0 => (m as f32) * 2f32.powi(-24),
        31 => if m == 0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
    };
    if s == 1 { -v } else { v }
}

/// `DS_NATIVE_ALONE_LOADS_WATCH=<hex program hash>` (diagnosis, `exec_takes`): that program's first
/// dispatch each flip, its records' load words logged as the record holds them (read from guest
/// memory now) and, for those copied from the mirror, the mirror's and guest memory's words.
fn loads_watch() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_NATIVE_ALONE_LOADS_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0))
}

/// `DS_NATIVE_ALONE_TAKE_CHECK=<n>` (diagnosis, `exec_takes`): every n-th take, the pages of its
/// ranges (32 at most) that no GPU work wrote since the last gather and drain are read back from
/// the mirror after the take and compared with guest memory. A page that differs is a CPU write
/// the take did not copy: logged (80 at most) with whether it had been copied before, whether the
/// take's look marked it, whether the write watch marked it at the take (written after the look)
/// and marks it now (written after the take), and whether it is imported.
fn take_check() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_ALONE_TAKE_CHECK").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Long flip ops logged (at most 200 a run).
static FLIP_PARTS: AtomicU64 = AtomicU64::new(0);
/// Heavy submissions logged (`Exec::take_heavy`), the first 300.
static HEAVY_SAID: AtomicU64 = AtomicU64::new(0);

/// A flip op's timed parts (`Op::Flip`), and the rest after them.
const FLIP_PART_NAMES: [&str; 11] = ["the frames' wait", "images given back", "the mirror's trim", "images filled", "the textures' changes", "compressed blocks", "the picture", "the pipeline cache's save", "the arms", "the private pages", "the rest"];

/// `DS_NATIVE_WALK_LISTS=0`: the walk's old way, every command's image bases looked up and its
/// pages and bases listed for the taint even when nothing is tainted, and each submission's op list
/// grown from empty. On (the default): those lists made only while something is tainted or a
/// watch is on (they are read only then), and the op list reserved at the submission's start to
/// its queue's last length (the walk's allocations ~13% of its thread at the level load, its
/// draws' lists and image bases most of them, run -064523).
fn walk_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WALK_LISTS").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_GROUP_CENSUS=<n>[,<from>]` (a diagnosis): at every n-th flip of the walk from flip
/// `from` on (600 by default; 12 a run at most), the memory each command of the frame after it reads and writes, and of the
/// frame after that the commands handed over up to 30 ms after its flip's hand-over, into
/// `group-census-<flip>.tsv` in the run's folder (by command: the title queue, the kind, the
/// program, the hand-over's time in us, each buffer range, image (its T#'s base, bytes 0) and
/// target, with whether the command writes it). It shows which commands of a frame the next
/// frame's first group (handed over right after the flip, NATIVE-DESIGN.md 8, the frame's pace)
/// must follow: those writing what it reads, or reading or writing what it writes.
/// `DS_NATIVE_PROG_CENSUS=1` (diagnosis, NATIVE-DESIGN.md 8.3): the walk's dispatches and draws
/// by program (a draw by its stages' pair), each counted with whether the op before it in the
/// submission was the same program again, whether it is indirect, and draws joined to the one
/// before (`join_draw`); the largest a flip since the last report in the executor's report.
fn prog_census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PROG_CENSUS").ok().as_deref() == Some("1"))
}

/// `prog_census`'s counts by (0 dispatch or 1 draw, program or pair): ops, after the same
/// program, indirect, joined.
static PROG_CENSUS: parking_lot::Mutex<Option<HashMap<(u8, u64, u64), [u64; 4]>>> = parking_lot::Mutex::new(None);

fn prog_census_note(kind: u8, key: u64, ps: u64, after_same: bool, indirect: bool, joined: bool) {
    let mut g = PROG_CENSUS.lock();
    let e = g.get_or_insert_with(HashMap::new).entry((kind, key, ps)).or_insert([0; 4]);
    e[0] += 1;
    e[1] += after_same as u64;
    e[2] += indirect as u64;
    e[3] += joined as u64;
}

/// `prog_census`'s line: a flip since the last one (`flips`: the executor's count), counts
/// started again.
fn prog_census_line(flips: u64) -> String {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let fl = flips.saturating_sub(LAST.swap(flips, Ordering::Relaxed)).max(1) as f64;
    let m = PROG_CENSUS.lock().take().unwrap_or_default();
    let mut out = Vec::new();
    for (kind, name) in [(0u8, "dispatches"), (1, "draws")] {
        let mut v: Vec<(&(u8, u64, u64), &[u64; 4])> = m.iter().filter(|(k, _)| k.0 == kind).collect();
        let total: u64 = v.iter().map(|x| x.1[0]).sum();
        let same: u64 = v.iter().map(|x| x.1[1]).sum();
        let joined: u64 = v.iter().map(|x| x.1[3]).sum();
        v.sort_by_key(|x| std::cmp::Reverse(x.1[0]));
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        let top = v.iter().take(16).map(|(k, c)| format!("{:016x}{} {:.0} ({:.0}% after itself, {:.0}% indirect, {:.0}% joined)", k.1, if k.0 == 1 { format!(":{:016x}", k.2) } else { String::new() }, c[0] as f64 / fl, pct(c[1], c[0]), pct(c[2], c[0]), pct(c[3], c[0]))).collect::<Vec<_>>().join(", ");
        out.push(format!("{name} {:.0} a flip in {} programs ({:.0}% after the same program, {:.0}% joined): {top}", total as f64 / fl, v.len(), pct(same, total), pct(joined, total)));
    }
    format!("over {} flips: {}", fl as u64, out.join("; "))
}

fn group_census() -> u64 {
    group_census_at().0
}

/// `group_census`'s every and from.
fn group_census_at() -> (u64, u64) {
    static N: OnceLock<(u64, u64)> = OnceLock::new();
    *N.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_GROUP_CENSUS").unwrap_or_default();
        let mut it = v.split(',').map(|x| x.trim().parse::<u64>().ok());
        let n = it.next().flatten().unwrap_or(0);
        (n, it.next().flatten().unwrap_or(600))
    })
}

/// The census's state (`group_census`): its phase (0 off, 1 the sampled frame, 2 the next one's
/// start), the sampled flip, the command's index in its frame, the files written, the next
/// flip's hand-over and the rows.
struct GroupCensus {
    phase: u8,
    flip: u64,
    idx: u32,
    files: u32,
    flip_hand: u64,
    rows: String,
}

static GROUP_CENSUS: parking_lot::Mutex<GroupCensus> = parking_lot::Mutex::new(GroupCensus { phase: 0, flip: 0, idx: 0, files: 0, flip_hand: 0, rows: String::new() });

/// The census at the walk's flip `flips` (`group_census`).
fn gc_flip(flips: u64) {
    let n = group_census();
    if n == 0 {
        return;
    }
    let mut g = GROUP_CENSUS.lock();
    match g.phase {
        0 => {
            if flips >= group_census_at().1 && flips % n == 0 && g.files < 12 {
                g.phase = 1;
                g.flip = flips;
                g.idx = 0;
                g.rows = String::from("phase\tidx\tqueue\tkind\tprog\thand_us\tbase\tbytes\tw\n");
            }
        }
        1 => {
            let hand = super::shadow::CUR_HAND_NS.load(Ordering::Acquire);
            g.phase = 2;
            g.flip_hand = hand;
            let idx = g.idx;
            use std::fmt::Write as _;
            let _ = writeln!(g.rows, "1\t{idx}\t-\tflip\t0\t{}\t0\t0\t0", hand / 1000);
            g.idx = 0;
        }
        _ => gc_write(&mut g),
    }
}

/// The census's file (`group_census`).
fn gc_write(g: &mut GroupCensus) {
    if let Some(dir) = crate::run_dir() {
        let _ = std::fs::write(dir.join(format!("group-census-{}.tsv", g.flip)), g.rows.as_bytes());
    }
    g.files += 1;
    g.phase = 0;
    g.rows = String::new();
}

/// A command's memory for the census (`group_census`): (base, bytes, written) each.
fn gc_note(queue: u32, kind: &str, prog: u64, mem: &[(u64, u64, bool)]) {
    if group_census() == 0 {
        return;
    }
    let mut g = GROUP_CENSUS.lock();
    if g.phase == 0 {
        return;
    }
    let hand = super::shadow::CUR_HAND_NS.load(Ordering::Acquire);
    if g.phase == 2 && hand > g.flip_hand + 30_000_000 {
        gc_write(&mut g);
        return;
    }
    let (ph, idx) = (g.phase, g.idx);
    g.idx += 1;
    use std::fmt::Write as _;
    let rows = &mut g.rows;
    if mem.is_empty() {
        let _ = writeln!(rows, "{ph}\t{idx}\t{queue:#x}\t{kind}\t{prog:016x}\t{}\t0\t0\t0", hand / 1000);
    }
    for &(b, n, w) in mem {
        let _ = writeln!(rows, "{ph}\t{idx}\t{queue:#x}\t{kind}\t{prog:016x}\t{}\t{b:#x}\t{n}\t{}", hand / 1000, w as u8);
    }
}

/// The guest address of the image the T# at `t` names (its first two dwords' base), for the
/// census (`group_census`).
fn tsharp_base(t: u64) -> Option<u64> {
    let v = guest_value(t, true)?;
    Some((((v >> 32) & 0xff) << 32 | (v & 0xffff_ffff)) << 8)
}

/// `DS_NATIVE_LANES=1` (with `DS_NATIVE_SHARE_COMPUTE=1`): the executor's lanes (`Exec::set_lane`):
/// the compute queues' ops on the compute-family queue. Their first form is serial (each change of
/// lane waits for the other lane's work), to try the second queue's recording and submission.
fn lanes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LANES").ok().as_deref() == Some("1"))
}

/// The lane of title queue `q`'s ops with the lanes on: `DS_NATIVE_LANES_QUEUES=<hex>[,<hex>...]`
/// the title queues on lane 1 (the compute-family queue), the rest on lane 0 beside the graphics
/// ring; every compute queue by default. Queue 0x50's one heavy submission a frame (the particles'
/// bundle, ~450 dispatches, ~8 ms of the GPU's ~37 at the level load, run -224859) is the work the
/// console runs beside graphics; the other compute queues alternate with graphics ~40 times a
/// flip, and each change of lane is a submission (NATIVE-FINDINGS.md 2026-12-01 ~06:28).
fn lane_of(q: u32) -> usize {
    static QS: OnceLock<Option<Vec<u32>>> = OnceLock::new();
    let qs = QS.get_or_init(|| {
        std::env::var("DS_NATIVE_LANES_QUEUES").ok().map(|v| v.split(',').filter_map(|h| u32::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()).collect())
    });
    match qs {
        _ if q == u32::MAX => 0,
        Some(v) => v.contains(&q) as usize,
        None => 1,
    }
}

/// `DS_NATIVE_LABEL_OVERLAY=0`: a take's copy of a page from guest memory leaves the CP's labels in
/// it as guest memory holds them, also those whose GPU write has not reached guest memory yet (as
/// before 2026-12-01: the copy put a label's old value back over the mirror's, see `Run::
/// pending_labels`).
fn label_overlay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LABEL_OVERLAY").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_ALONE_TAKE_CHECK_FROM=<flip>`: the take checks begin at that executor flip (their
/// detailed lines are 80 at most: the boot's would use them up).
fn take_check_from() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_ALONE_TAKE_CHECK_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Whether [base, base + size) lies in the map window (where pages are marked and imported).
fn in_window(base: u64, size: u64) -> bool {
    base >= MARKS_BASE && base.saturating_add(size) <= MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES
}

/// A record's load words read from guest memory now (`exec_takes`, in place of a snapshot's
/// copy): the words changed.
/// A fast 64-bit hasher of good quality for the keys that name pipelines (`Run::draw`: a collision
/// would give two render states one pipeline): each 8 bytes of the stream (and its length) folded
/// in by a 128-bit multiply, as wyhash does. SipHash's rounds there were ~1.2% of the executor's
/// thread standing at Sec01 (run -010821).
#[derive(Default)]
struct KeyHasher(u64);

impl KeyHasher {
    const K0: u64 = 0xa076_1d64_78bd_642f;
    const K1: u64 = 0xe703_7ed1_a0b4_28db;
    const K2: u64 = 0x8ebc_6af0_9c88_c6e3;

    fn mum(a: u64, b: u64) -> u64 {
        let r = (a as u128).wrapping_mul(b as u128);
        (r as u64) ^ ((r >> 64) as u64)
    }
}

impl std::hash::Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.0 = Self::mum(self.0 ^ u64::from_le_bytes(w) ^ Self::K0, Self::K1 ^ c.len() as u64);
        }
    }

    fn finish(&self) -> u64 {
        Self::mum(self.0 ^ Self::K2, Self::K1)
    }
}

fn patch_from_guest(rec: &mut RecRef, loads: &[(u32, u64, u32)], prog: u64) -> u64 {
    // (`DS_NATIVE_ALONE_GUEST_WORDS=0`, diagnosis: the walk's words kept.)
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("DS_NATIVE_ALONE_GUEST_WORDS").ok().as_deref() == Some("0")) {
        return 0;
    }
    let mut words = 0;
    // (A load's words copied out of guest memory at once and compared as a slice: read word by word
    // with a bounds check each, these patches were ~5% of the executor's thread in heavy views,
    // run -020852.)
    let mut buf = [0u32; 64];
    // (The last range found readable: a record's loads often repeat one. A span looked up for the
    // next loads cost more than the fast check it saved, ~3% of the executor's thread, run -045316.)
    let mut ok = (0u64, 0u64);
    for &(at, a, n) in loads {
        let a = a & !3;
        if n == 0 {
            continue;
        }
        let len = 4 * n as u64;
        if !(a >= ok.0 && a.saturating_add(len) <= ok.1) {
            if !readable(a, len) {
                continue;
            }
            ok = (a, a + len);
        }
        let at = at as usize;
        let n = (n as usize).min(rec.words().len().saturating_sub(at));
        let mut k = 0;
        while k < n {
            let c = (n - k).min(buf.len());
            unsafe { std::ptr::copy_nonoverlapping((a + 4 * k as u64) as *const u32, buf.as_mut_ptr(), c) };
            if rec.words()[at + k..at + k + c] != buf[..c] {
                let dst = &mut rec.words_mut()[at + k..at + k + c];
                for (j, (d, &v)) in dst.iter_mut().zip(&buf[..c]).enumerate() {
                    if *d != v {
                        // (The first ones logged: words a write-back changed after the walk read
                        // them, which the landed stamps catch, `stamp_landed`.)
                        static LOGGED: AtomicU64 = AtomicU64::new(0);
                        if LOGGED.fetch_add(1, Ordering::Relaxed) < 48 {
                            let w = a + 4 * (k + j) as u64;
                            crate::info!("native exec: a record's load word changed since the walk: program {prog:016x}, guest {w:#x} (allocator {}), {:#x} at the walk, {v:#x} now", crate::engine::owner(w), *d);
                        }
                        *d = v;
                        words += 1;
                    }
                }
            }
            k += c;
        }
    }
    words
}

/// `DS_NATIVE_ALONE_EXACT_ALL=1` (with exact write-backs; diagnosis): every page of the map's
/// window wanted, so every GPU store there reaches guest memory, not only ranges of 64 KiB or
/// less: GPU results the CPU reads from larger buffers (alone mode's write-backs left them stale).
fn exact_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    (*ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_EXACT_ALL").ok().as_deref() == Some("1")) || COHERENT.load(Ordering::Relaxed)) && exact_wb()
}

/// `native set arm 0|1` (A/B; off by default, `DS_NATIVE_ARM=1` on): quiet take windows of the GPU-private allocators
/// (the engine map's GPU-type `PageAllocator`, `HeapAllocator` and `BucketAllocator`; not textures,
/// render targets or the frame arena) armed through the host against CPU writes (`Run::arm_round`),
/// and a take passes over the look of a window whose pages are all still armed: a CPU write there
/// faults first, the host answers it and clears the page's armed bit, so the window is looked at
/// again. The takes' looks of the write watch were ~10% of the executor's thread standing at Sec01's
/// start, most of their ranges those allocators' (NATIVE-FINDINGS.md 2026-11-30). Also C4's first
/// step (a held page is an armed one, FRONTEND4.md).
pub static AB_ARM: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// `native set armcpu 0|1` (A/B; on by default since 2026-12-01 ~04:00, `DS_NATIVE_ARM_CPU_HEAP=0`
/// off): the CPU-type heap's quiet windows armed too (`Run::arm_flip`'s targets): the executor
/// -0.8 ms a flip standing at Sec01's start beside the GPU-type allocators' arming and the
/// recording worker, +0.6% flips (run -024958). Its first A/B (~01:30 that night) lost the
/// courtyard's floor tiles: the labels' race, found later that night (NATIVE-TRIED.md).
pub static AB_ARM_CPU: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn arm_cpu_on() -> bool {
    ::native::exec::ab(&AB_ARM_CPU, || std::env::var("DS_NATIVE_ARM_CPU_HEAP").ok().as_deref() != Some("0"))
}

fn arm_on() -> bool {
    // (On by default from 2026-12-01 ~03:35 (the executor -1.2 ms a flip standing at Sec01's start,
    // +1% flips, run -022711) to 2026-12-06 evening: each write fault on an armed page stops the
    // whole process while the host answers it, and the arrivals' thousands (4,790-12,195 in 16
    // flips) held the executor's thread off its CPU for over half of its busy time in their slow
    // frames. Off, a walk's three arrivals ran 42.1, 43.9 and 38.6 flips a second against 36.3-38.1,
    // 33.5-36.5 and 37.0-37.8, the hitches over the median 807 ms against 2,612-2,765, the
    // standing windows the same within 1-5% (runs -182722, -182056, -183138; NATIVE-FINDINGS.md).)
    alone() && crate::hosted::on() && ::native::exec::ab(&AB_ARM, || std::env::var("DS_NATIVE_ARM").ok().as_deref() == Some("1"))
}

/// Flips a window must go unwritten before it is armed, doubled for it each time a CPU write ended
/// its arming (`Run::win_level`, at most `ARM_LEVEL_MAX` doublings), as main's front end 2 does.
/// (Counted in looks, 8 in a row, the boot armed windows the title then wrote: 13,243 faults the
/// host answered in 5 s, run -003339.)
const ARM_QUIET_FLIPS: u32 = 30;
const ARM_LEVEL_MAX: u8 = 6;
/// The brake: past this many faults the host answered on armed pages since the last round (16
/// flips), the title is rewriting memory armed as quiet (the boot and the level loads made ~13,000
/// in 5 s, each stopping the whole process, runs -003339, -003749): every window disarmed and none
/// armed for `ARM_PAUSE_FLIPS`. At 256 it fired every time arming came back in play (276-829
/// faults in the round, the windows the title writes now and then armed again together), so
/// arming was off for most of play; with no brake the faults in play were under one a flip and
/// none for minutes, and the level load's ~41 a flip cost it nothing to see (NATIVE-FINDINGS.md
/// 2026-12-02, run -114535). Now a storm's brake only (256 a flip), back soon after: the walk
/// +11% against the old brake (256 a round, 600 flips' pause), runs -115109 and -115434.
const ARM_FAULT_BRAKE: u64 = 4096;
const ARM_PAUSE_FLIPS: u64 = 128;

/// `DS_NATIVE_ARM_BRAKE=<n>`: the brake's limit (`ARM_FAULT_BRAKE` by default).
fn arm_brake() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_ARM_BRAKE").ok().and_then(|v| v.parse().ok()).unwrap_or(ARM_FAULT_BRAKE))
}

/// `DS_NATIVE_ARM_BUDGET_US=<us>`: a round's arming stops once it has taken this long, the quiet
/// windows left armed by the rounds after (3,000 by default, 0: no limit). Rounds at arrivals took
/// 40-114 ms on the executor's thread, the census's "executor: flips" hitches (runs -023442,
/// -024427).
fn arm_budget() -> Duration {
    static N: OnceLock<u64> = OnceLock::new();
    Duration::from_micros(*N.get_or_init(|| std::env::var("DS_NATIVE_ARM_BUDGET_US").ok().and_then(|v| v.parse().ok()).unwrap_or(3000)))
}

/// `DS_NATIVE_ARM_CENSUS=1` (diagnosis): the faults the host answered on armed pages, drained from
/// its ring at each arming round, counted by the engine allocator owning the page and by the
/// faulting instruction; reported every 640 flips.
fn arm_census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ARM_CENSUS").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_ARM_PAUSE=<n>`: the brake's pause in flips (`ARM_PAUSE_FLIPS` by default).
fn arm_pause() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_ARM_PAUSE").ok().and_then(|v| v.parse().ok()).unwrap_or(ARM_PAUSE_FLIPS))
}

/// Exact write-backs: a translation's store marks, in front end 2's form: a store tests its page's
/// touched bit before setting it, and the lanes marking one map word combine their bits through
/// partitioned subgroups where the device has them. (The ballot form alone held the NVIDIA
/// driver over 3 minutes compiling program 51e1eb7e94b9c739 at the gate's load, its memory
/// growing, run -154654.)
fn exact_marks(s: &mut rdna::translate::Spec, partitioned: bool) {
    s.write_marks = exact_wb();
    s.marks_held = exact_wb() && gpu_private_on();
    s.touch_test = exact_wb();
    s.marks_part = exact_wb() && partitioned;
    s.mark_twice = exact_wb() && mark_twice();
    s.marks_call = exact_wb() && partitioned && marks_call_on();
}

/// The store marks in one function of the module, called at every store (`Spec::marks_call`;
/// `DS_NATIVE_MARKS_CALL=0` made at every store, the old way): made at every store they more than
/// doubled the driver's time to make a module, in one function a marked module takes 64% of that,
/// the GPU's time and the pages written back the same (NATIVE-FINDINGS.md 2026-12-05).
fn marks_call_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MARKS_CALL").ok().as_deref() != Some("0"))
}

/// GPU-private memory (core system 2's GPU side, NATIVE-DESIGN.md 7l; on by default in alone mode
/// since 2026-12-03, `DS_NATIVE_GPU_PRIVATE=0` off): the MiBs the engine map gives to the GPU-type
/// `RTSharedAllocator` (the render targets' shared memory; `DS_NATIVE_GPU_PRIVATE=<name
/// prefix>[+<prefix>...]` names others, for probes) have their GPU stores left unmarked (C5,
/// `Spec::marks_held`, the written-bit map's held region set per MiB, `Run::private_flip`), so the
/// gathers never store them into guest memory: ~42% of the gathers' pages over a run and their
/// largest gathers (runs -101411 and -104142, NATIVE-FINDINGS.md 2026-12-03). Their words stay in
/// the mirror; the CPU's reads there would be stale. The title's CPU leaves that memory alone in
/// play (`DS_NATIVE_GPU_PRIVATE_WATCH`); the GPU-type `PageAllocator` cannot be held this way (the
/// walk reads it: the picture broke, run -105821). Counted: our own reads there
/// (`native::exec::PRIVATE_READS`) and the uploads that put guest words back over the mirror's, by
/// their call site (`PRIVATE_UPLOADS`, `native::exec::private_sites`).
fn gpu_private_names() -> &'static [String] {
    static N: OnceLock<Vec<String>> = OnceLock::new();
    N.get_or_init(|| match std::env::var("DS_NATIVE_GPU_PRIVATE").ok().as_deref() {
        Some("0") | Some("") => Vec::new(),
        None | Some("1") => vec!["RTSharedAllocator".to_string()],
        Some(v) => v.split(['+', ',']).map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
    })
}

/// The title's labels written into the mirror as buffer markers at the bottom of the pipe, with no
/// barrier before or after them (`Exec::write_marker`; a wait on such a label still asks for its
/// barrier): RELEASE_MEM's, and a WRITE_DATA of up to 4 dwords met while a full barrier is already
/// asked for (the title's partial flush before its label, a wait, an earlier label), that barrier
/// left asked for the next command. Otherwise a full barrier pair around each label (~290 a flip
/// at the level load, a queue's wait on its own label 1-4 marks later). On by default in alone
/// mode since 2026-12-03 (the GPU ~1.6 ms a flip lighter, the level load +3.5%, the turn +7.5%);
/// `DS_NATIVE_LABEL_MARKERS=0` off, `=1` RELEASE_MEM's only.
fn label_markers() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS_NATIVE_LABEL_MARKERS").ok().and_then(|v| v.parse().ok()) {
        Some(v) => v,
        None if alone() => 2,
        None => 0,
    })
}

fn gpu_private_on() -> bool {
    alone() && !gpu_private_names().is_empty()
}

/// `DS_NATIVE_GPU_PRIVATE_WATCH=1` (diagnosis): the held MiBs (`DS_NATIVE_GPU_PRIVATE`) armed
/// against any access through the host every 256 flips (not the arm targets' windows, which are
/// `Run::arm_flip`'s), so the CPU's touches of them show: the pages whose armed bits a fault
/// cleared since their arming are counted (`PRIVATE_TOUCHED`), and with `DS_NATIVE_ARM_CENSUS=1`
/// the faults are listed by owner and instruction. A touched page read the guest's stale words
/// (the GPU's stay in the mirror).
fn gpu_private_watch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GPU_PRIVATE_WATCH").ok().as_deref() == Some("1"))
}

/// `gpu_private_watch`: the held pages the CPU touched (their armed bits cleared by a fault), the
/// MiBs armed, and those the host could not arm.
static PRIVATE_TOUCHED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `DS_NATIVE_MARK_TWICE=1` (timing diagnosis): every marked store sets its dwords' bits twice
/// (`Spec::mark_twice`), so the marks' share of the GPU's time shows as the difference.
fn mark_twice() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MARK_TWICE").ok().as_deref() == Some("1"))
}

/// Set once the written-bit map is made (the executor's start, alone mode).
static EXACT_ON: AtomicBool = AtomicBool::new(false);

/// The preparation's (`libprep`, which makes no executor): the exact write-backs taken as on when
/// the executor's start would turn them on (alone mode, `DS_NATIVE_ALONE_EXACT`), so its modules
/// mark their stores as play's do and play finds them in the store. Without it the prepared
/// compute pipelines were unmarked and play compiled its own (272 from the records against 3,081
/// compiled on the new-player walk, run -124259).
pub(super) fn exact_for_preparation() -> bool {
    let on = alone() && alone_default("DS_NATIVE_ALONE_EXACT");
    EXACT_ON.store(on, Ordering::Relaxed);
    on
}

/// `DS_NATIVE_ALONE_WB=0` (diagnosis): alone mode without write-backs (dispatches' and DMA copies').
fn alone_wb_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_WB").ok().as_deref() != Some("0"))
}

/// Exact write-backs, on the guest thread: the gather ring's records from the last consumed to its
/// head written to guest memory (each page's marked dwords, runs of them at a time), then marked
/// consumed (the GPU's next gathers may reuse their slots).
/// Exact write-backs: the gather's ring's peak occupancy (records taken and not consumed at once,
/// the gather's header dword 6).
static WB_PEAK: AtomicU64 = AtomicU64::new(0);

/// `DS_NATIVE_LOADS_WHY=1` (diagnosis): the records' loads checked by range (`Run::loads_clean`)
/// counted by answer, logged with the loads' 600-flip line: clean, outside the window or past three
/// ranges, on GPU writes not yet landed, on landed stamps after the
/// hand-over.
fn loads_why_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LOADS_WHY").ok().as_deref() == Some("1"))
}

static LOAD_CLEAN_WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The page ranges `Run::loads_clean` gathers a record's loads into at most.
const LOAD_RANGES: usize = 3;

/// `DS_NATIVE_LANDED_EXACT=0` (A/B; core system 2): the write-backs' landings stamped from the
/// pages of the ranges the work wrote, a 64 KiB block at a time (`Run::stamp_landed`), as before
/// 2026-12-04. Otherwise from what landed in guest memory: the pages the gathers wrote dwords into,
/// through the ring's records or straight into imported guest memory (the gather's landed list,
/// `rdna::kernels::WB_LANDED_N`; `wb_apply`, `GATHER_LANDED`) and the range write-backs' pages in the window
/// (`Run::ranges_pending`), each page stamped beside its block (`Run::landed_pg`). The written
/// ranges are whole buffers: ~74% of the records' loads read again at the level load lay on pages
/// no gather ever wrote back (`DS_NATIVE_LOAD_DWORDS=1`, NATIVE-FINDINGS.md 2026-12-04).
fn landed_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LANDED_EXACT").ok().as_deref() != Some("0"))
}

/// `landed_exact`: the pages each gather's records wrote dwords into (absolute page numbers), with
/// the timeline value of its guest point, put here by the guest thread before it passes that value
/// (`GUEST_V_DONE`) and taken by the executor once it sees it passed (`Run::settle_gathers`); and
/// the lowest value held (`u64::MAX` none).
static GATHER_LANDED: parking_lot::Mutex<Vec<(u64, Vec<u64>)>> = parking_lot::Mutex::new(Vec::new());
static GATHER_LANDED_FIRST: AtomicU64 = AtomicU64::new(u64::MAX);
/// `landed_exact`: each gather ring's landed list read so far (the ring's mapping, the list's
/// consumed count), and the highest timeline value whose gather's list ran over
/// (`rdna::kernels::WB_LANDED_N` unread): the written ranges' pages stamped up to it instead.
static LANDED_CONSUMED: parking_lot::Mutex<Vec<(usize, u32)>> = parking_lot::Mutex::new(Vec::new());
static LANDED_LOST: AtomicU64 = AtomicU64::new(0);
/// `landed_exact`: the pages the gathers' landed lists gave so far.
static WB_LANDED_LISTED: AtomicU64 = AtomicU64::new(0);

/// Whether a write-back landed on page `i` of the window (from `MARKS_BASE`) after look clock `h`:
/// its block's stamp, and with `landed_exact` (page stamps made) its own.
fn landed_after(at: &[u64], pg: &[Option<Box<[u64]>>], i: usize, h: u64) -> bool {
    at.get(i >> LANDED_SHIFT).is_some_and(|&c| c > h) && (pg.is_empty() || pg.get(i / COPY_CHUNK).and_then(|c| c.as_ref()).is_some_and(|c| c[i % COPY_CHUNK] > h))
}

fn wb_apply(ptr: usize, heads: usize, k: u64, v: u64) {
    let hdr = ptr as *mut u32;
    let head = unsafe { std::ptr::read_volatile((heads as *const u32).add((k % ::native::exec::WB_HEADS) as usize)) };
    let consumed = unsafe { std::ptr::read_volatile(hdr.add(1)) };
    let n = ::native::exec::WB_RING_N.load(Ordering::Relaxed);
    // (A head behind the consumed or a lap past it: none written back, logged.)
    if head.wrapping_sub(consumed) > n {
        static BAD: AtomicU64 = AtomicU64::new(0);
        if BAD.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::warn!("native exec: alone mode: exact write-backs: gather {k}'s head {head} against {consumed} consumed: its records left out");
        }
        if head.wrapping_sub(consumed) < u32::MAX / 2 {
            unsafe { std::ptr::write_volatile(hdr.add(1), head) };
        }
        return;
    }
    let rec_dw = rdna::kernels::WB_GATHER_RECORD_DWORDS as usize;
    let (mut pages, mut dwords) = (0u64, 0u64);
    let mut slot = consumed;
    let exact = landed_exact();
    let mut touched: Vec<u64> = Vec::new();
    while slot != head {
        let rec = unsafe { hdr.add(rdna::kernels::WB_GATHER_HEADER_DWORDS as usize + (slot & (n - 1)) as usize * rec_dw) };
        let page = unsafe { std::ptr::read_volatile(rec) } as u64;
        let base = MARKS_BASE + page * 4096;
        if exact {
            touched.push(base >> 12);
        }
        // (Not imported, or it would not have come through the ring: its window wanted.)
        super::imports::ask(base);
        // (Stored straight from the ring, in cached memory (`Gpu::buffer_cached`: read uncached
        // it took 1-3.6 s a gather at the boot's and the level's start, NATIVE-FINDINGS.md
        // 2026-12-04 morning), main's caches invalidated once for the page's written span after
        // its stores.)
        let ok = crate::gpu::cp::valid(base, 4096);
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for w in 0..32usize {
            let mut m = unsafe { std::ptr::read_volatile(rec.add(1 + w)) };
            while m != 0 {
                let b = m.trailing_zeros();
                let run = (!(m >> b)).trailing_zeros().min(32 - b);
                let d0 = w * 32 + b as usize;
                if wb_turn_on() {
                    let vals: Vec<u32> = (0..run as usize).map(|k| unsafe { std::ptr::read_volatile(rec.add(33 + d0 + k)) }).collect();
                    wb_turn_count(1, base + 4 * d0 as u64, &vals);
                }
                if ok {
                    for k in d0..d0 + run as usize {
                        unsafe { std::ptr::write_volatile((base + 4 * k as u64) as *mut u32, std::ptr::read_volatile(rec.add(33 + k))) };
                    }
                    lo = lo.min(d0);
                    hi = hi.max(d0 + run as usize);
                }
                dwords += run as u64;
                m = if b + run >= 32 { 0 } else { m & !(((1u32 << run) - 1) << b) };
            }
        }
        if hi > lo {
            crate::gpu::cp::native_guest_invalidate(base + 4 * lo as u64, 4 * (hi - lo) as u64);
        }
        pages += 1;
        slot = slot.wrapping_add(1);
    }
    unsafe { std::ptr::write_volatile(hdr.add(1), head) };
    // (`landed_exact`: the pages it stored straight into imported guest memory, from its landed
    // list up to its head after this gather. Those had been missed: the fault family's casts in 1
    // of 3 boots, run -014023.)
    if exact {
        let lh = unsafe { std::ptr::read_volatile((heads as *const u32).add((::native::exec::WB_HEADS + k % ::native::exec::WB_HEADS) as usize)) };
        let mut g = LANDED_CONSUMED.lock();
        let i = match g.iter().position(|e| e.0 == ptr) {
            Some(i) => i,
            None => {
                g.push((ptr, 0));
                g.len() - 1
            }
        };
        let from = g[i].1;
        let cnt = lh.wrapping_sub(from);
        if cnt > rdna::kernels::WB_LANDED_N {
            LANDED_LOST.fetch_max(v, Ordering::Release);
            static LOST: AtomicU64 = AtomicU64::new(0);
            if LOST.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("native exec: alone mode: exact write-backs: gather {k}'s landed list ran over ({cnt} pages since the last read): the written ranges' pages stamped instead");
            }
        } else {
            let at = rdna::kernels::WB_GATHER_HEADER_DWORDS as usize + n as usize * rec_dw;
            let base_pg = MARKS_BASE >> 12;
            for j in 0..cnt {
                let slot = (from.wrapping_add(j) & (rdna::kernels::WB_LANDED_N - 1)) as usize;
                touched.push(base_pg + unsafe { std::ptr::read_volatile(hdr.add(at + slot)) } as u64);
            }
            WB_LANDED_LISTED.fetch_add(cnt as u64, Ordering::Relaxed);
        }
        g[i].1 = lh;
    }
    if !touched.is_empty() {
        let mut g = GATHER_LANDED.lock();
        g.push((v, touched));
        GATHER_LANDED_FIRST.fetch_min(v, Ordering::Release);
    }
    WB_APPLIED[0].fetch_add(pages, Ordering::Relaxed);
    WB_APPLIED[1].fetch_add(dwords, Ordering::Relaxed);
    let dropped = unsafe { std::ptr::read_volatile(hdr.add(2)) } as u64;
    let before = WB_APPLIED[2].swap(dropped, Ordering::Relaxed);
    // (Gathers that dropped pages, the first 60: their marks were cleared, those GPU writes never
    // reach guest memory. Drops at the level's start came with the fault family's casts,
    // NATIVE-FINDINGS.md 2026-12-04.)
    if dropped > before {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 60 {
            crate::warn!("native exec: alone mode: exact write-backs: gather {k} dropped {} pages (the ring of {n} records full; {pages} applied from it now, {} dropped so far): those GPU writes are lost to guest memory", dropped - before, dropped);
        }
    }
    WB_APPLIED[3].store(unsafe { std::ptr::read_volatile(hdr.add(4)) } as u64, Ordering::Relaxed);
    WB_PEAK.fetch_max(unsafe { std::ptr::read_volatile(hdr.add(6)) } as u64, Ordering::Relaxed);
}

/// `DS_NATIVE_WB_TURN=1` (diagnosis): the write-backs' dwords that turn a guest 0 into 1 counted
/// by kind (whole ranges from the mirror, the gather's marked dwords), the first 40 of each logged
/// with their address. The fog fault's lead (NATIVE-FINDINGS.md 2026-12-03): a title's flag reset
/// to 0 read 1 again before its producer ran, perhaps a whole range from the mirror written back
/// over the reset.
fn wb_turn_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("DS_NATIVE_WB_TURN").ok().as_deref() == Some("1");
        if on {
            crate::info!("native exec: alone mode: the write-backs' dwords that turn a guest 0 into 1 counted (DS_NATIVE_WB_TURN)");
        }
        on
    })
}

/// `wb_turn_on`'s counts by kind (0 whole ranges, 1 the gather, 2 the labels): dwords written,
/// changed, 0 to 1.
static WB_TURN: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];

/// `wb_turn_on`: the turns from 0 to 1 of flags the census saw reset (`shadow::reset_seen`).
static WB_TURN_RESET: AtomicU64 = AtomicU64::new(0);

/// `DS_NATIVE_WB_TURN=1`: the last CP write the executor ran to each flag the census saw reset
/// (the executor's flip, the queue), for `Run::flag_pass_note`; the first 200 logged.
static FLAG_WRITES: parking_lot::Mutex<Option<HashMap<u64, (u64, u32)>>> = parking_lot::Mutex::new(None);

fn flag_write_note(a: u64, flip: u64, q: u32, v: u32, due: u64) {
    FLAG_WRITES.lock().get_or_insert_with(HashMap::new).insert(a, (flip, q));
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 200 {
        crate::info!("native exec: a CP write to flag {a:#x}, seen reset by the census, by queue {q:#x} at the executor's flip {flip}: {v:#x} (due at {due})");
    }
}

fn wb_turn_count(kind: usize, a: u64, words: &[u32]) {
    if !crate::gpu::cp::guest_readable(a, 4 * words.len() as u64) {
        return;
    }
    let mut changed = 0u64;
    for (k, &w) in words.iter().enumerate() {
        let at = a + 4 * k as u64;
        let old = unsafe { std::ptr::read_volatile(at as *const u32) };
        if old != w {
            changed += 1;
            if old == 0 && w == 1 {
                if super::shadow::reset_seen(at) {
                    let r = WB_TURN_RESET.fetch_add(1, Ordering::Relaxed);
                    if r < 80 {
                        crate::info!("native exec: alone mode: {} turns flag {at:#x}, seen reset by the census, from 0 to 1 ({} such so far)", ["a whole range's write-back", "the gather", "a label's write"][kind], r + 1);
                    }
                }
                let i = WB_TURN[kind][2].fetch_add(1, Ordering::Relaxed);
                if i < 40 || i % 2000 == 0 {
                    let what = ["a whole range's write-back", "the gather", "a label's write"][kind];
                    crate::info!("native exec: alone mode: {what} turns {at:#x} from 0 to 1 (written {a:#x}+{:#x}; such dwords so far {}; whole ranges' dwords written {}, changed {}; the gather's {}, {})", 4 * words.len(), i + 1, WB_TURN[0][0].load(Ordering::Relaxed), WB_TURN[0][1].load(Ordering::Relaxed), WB_TURN[1][0].load(Ordering::Relaxed), WB_TURN[1][1].load(Ordering::Relaxed));
                }
            }
        }
    }
    WB_TURN[kind][0].fetch_add(words.len() as u64, Ordering::Relaxed);
    WB_TURN[kind][1].fetch_add(changed, Ordering::Relaxed);
}

/// Exact write-backs: pages and dwords written to guest memory, and the pages the gather dropped (its
/// ring full), so far.
static WB_APPLIED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Alone mode: waits until the submissions that last wrote `ranges` (among the ranges written
/// back) are done and written back, at most `limit`: None when none was pending, else whether
/// they were in time. (`cullread`'s reads of the cull counts and walks of the view masks: the
/// console's GPU has run those culls by then; the executor runs behind, and the title walked
/// masks seconds older than the draws' walk found, 202 of 16,946 bits changed, run -132628.)
/// The title's reads of GPU results waiting now for the executor (`alone_wait_writes`), for the
/// executor's stall reports.
static READS_WAITING: AtomicU64 = AtomicU64::new(0);

/// The title's reads of GPU results waiting now (`alone_wait_writes`; the hitch recorder).
pub fn reads_waiting() -> u64 {
    READS_WAITING.load(Ordering::Relaxed)
}

pub fn alone_wait_writes(ranges: &[(u64, u64)], limit: Duration) -> Option<bool> {
    // (`DS_NATIVE_ALONE_WAIT_LOG=<n>`, diagnosis: the first n waits and every 50th after, each
    // with its range, the submissions it needs, how far the walk and the guest thread were then,
    // and its time.)
    static LOG_N: OnceLock<u64> = OnceLock::new();
    let log_n = *LOG_N.get_or_init(|| std::env::var("DS_NATIVE_ALONE_WAIT_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    // (Blocks not looked at before: watched from now on, and this read waits for every submission
    // walked so far, whose writes to them were not noted.)
    let fresh = {
        let mut fresh = false;
        let mut w = ALONE_WATCHED.lock();
        for &(a, n) in ranges {
            if n == 0 {
                continue;
            }
            for b in (a >> 16)..=((a + n - 1) >> 16) {
                fresh |= w.insert(b);
            }
        }
        fresh
    };
    if fresh {
        ALONE_ANY_WATCHED.store(true, Ordering::Relaxed);
    }
    // (The submissions the title made before this read walked first: with the walk on a thread of
    // its own the writers of these ranges may not be noted yet, `shadow::walked_up`. Not when the
    // pre-walk finds that none of them the walk has not finished writes these ranges,
    // `shadow::prewalk_clear`: blocks read the first time always wait.)
    let clear = !fresh && super::shadow::prewalk_clear(ranges, limit) == Some(true);
    if !clear && !super::shadow::walked_up(limit) {
        static LATE: AtomicU64 = AtomicU64::new(0);
        if LATE.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::warn!("native exec: alone mode: a read of the title's GPU results waited {} ms for the walk of its submissions and went on", limit.as_millis());
        }
    }
    let need: Vec<(u32, u64)> = if fresh {
        ALONE_WALKED.lock().iter().map(|(&q, &w)| (q, w)).collect()
    } else {
        let g = ALONE_WRITERS.lock();
        let Some(m) = g.as_ref() else { return None };
        let mut need: BTreeMap<u32, u64> = BTreeMap::new();
        for &(a, n) in ranges {
            if n == 0 {
                continue;
            }
            for b in (a >> 16)..=((a + n - 1) >> 16) {
                for &(s0, e0, q, i) in m.get(&b).map_or(&[][..], |v| &v[..]) {
                    if s0 < a + n && a < e0 {
                        let e = need.entry(q).or_insert(0);
                        *e = (*e).max(i);
                    }
                }
            }
        }
        need.into_iter().collect()
    };
    let met = || {
        let d = ALONE_DONE.lock();
        need.iter().all(|&(q, i)| d.get(&q).is_some_and(|&x| x >= i))
    };
    if need.is_empty() || met() {
        return None;
    }
    let t = Instant::now();
    let before = (log_n > 0).then(|| (ALONE_DONE.lock().clone(), ALONE_WALKED.lock().clone()));
    // (Woken as the guest thread notes submissions done, `shadow::progress_notify`, instead of
    // polling in 100 us sleeps.)
    READS_WAITING.fetch_add(1, Ordering::Relaxed);
    let ok = super::shadow::progress_wait(limit, || met() || EXEC_STOP.load(Ordering::Relaxed)) && met();
    READS_WAITING.fetch_sub(1, Ordering::Relaxed);
    if let Some((done, walked)) = before {
        let k = ALONE_READ_WAITS[0].load(Ordering::Relaxed);
        if k < log_n || k % 50 == 0 {
            let at: Vec<String> = need.iter().map(|&(q, i)| format!("queue {q:#x} submission {i} (done {}, walked {})", done.get(&q).copied().unwrap_or(0), walked.get(&q).copied().unwrap_or(0))).collect();
            crate::info!("native exec: alone mode: the title's read of {:#x}+{:#x} ({} ranges) waited {:.2} ms for {}; other queues done {:?}, walked {:?}", ranges[0].0, ranges[0].1, ranges.len(), t.elapsed().as_secs_f64() * 1e3, at.join(", "), done, walked);
        }
    }
    ALONE_READ_WAITS[0].fetch_add(1, Ordering::Relaxed);
    ALONE_READ_WAITS[1].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    if !ok && ALONE_READ_WAITS[2].fetch_add(1, Ordering::Relaxed) < 8 {
        crate::warn!("native exec: alone mode: a read of the title's GPU results ({:#x}+{:#x}, allocator {}) waited {} ms for submissions {need:x?} (queue, number) and went on without them (done: {:x?})", ranges[0].0, ranges[0].1, crate::engine::owner(ranges[0].0), limit.as_millis(), ALONE_DONE.lock());
    } else if ok && t.elapsed() > Duration::from_millis(900) {
        static LONG: AtomicU64 = AtomicU64::new(0);
        if LONG.fetch_add(1, Ordering::Relaxed) < 40 {
            crate::info!("native exec: alone mode: a read of the title's GPU results ({:#x}+{:#x}, allocator {}) waited {:.0} ms for submissions {need:x?} (queue, number), in time", ranges[0].0, ranges[0].1, crate::engine::owner(ranges[0].0), t.elapsed().as_secs_f64() * 1e3);
        }
    }
    Some(ok)
}

/// Alone mode: the largest written range of a dispatch written back to guest memory (counters,
/// flags and small structures the CPU reads; main's front end 2 writes every GPU-written dword
/// back, NATIVE-DESIGN.md 7j step 5).
const WB_RANGE_MAX: u64 = 64 << 10;

/// Alone mode: a command processor effect for guest memory and the title (`Op::Guest`).
pub(super) struct GuestOp {
    addr: u64,
    /// A label's dwords (none: no write).
    data: Vec<u32>,
    /// The GPU clock written at `addr`.
    timestamp: bool,
    /// `agcdriver::raise_eop` with this context.
    interrupt: Option<u32>,
    /// A flip: handle, display buffer index, argument, the walk's tag, and when the title handed
    /// its submission over, the pre-walk and the records' thread handed its chunk on and the walk
    /// walked it (`shadow::hand_clock_ns`).
    flip: Option<(i32, i32, i64, u64, [u64; 4])>,
    /// A small DMA copy's source and size: guest memory's bytes copied to `addr` (labels one queue
    /// sets for another, DMA_DATA).
    copy: Option<(u64, u64)>,
    /// GetLodStats (the title's texture streaming feedback): its buffer, size and flags.
    lod: Option<(u64, u64, u32)>,
}

/// What the guest thread does once the GPU has passed a value (`Run::guest`).
enum GuestDone {
    Write(u64, Vec<u32>),
    Clock(u64),
    Eop(u32),
    /// A flip's ticket, and when the title handed its submission over, the pre-walk and the
    /// records' thread handed it on, the walk walked it and the executor reached it (`chain_note`).
    Commit(u64, [u64; 5]),
    Copy(u64, u64, u64),
    /// GetLodStats: the title's buffer, the reset, and with measured statistics main's readback
    /// slot number and the host address of the executor's copy of them (`Exec::lod_stats_copy`).
    Lod(u64, bool, Option<(usize, usize)>),
    /// Write-backs: the ring's address, (ring offset, guest address, bytes), the release handle and
    /// the value to release.
    WriteBacks(usize, Vec<(u64, u64, u64)>, std::sync::Arc<AtomicU64>, u64),
    /// A queue's submission (its number) done, its write-backs made (`alone_wait_writes`).
    SubEnd(u32, u64),
    /// Guest ranges GPU work wrote since the last gather, its dwords now in guest memory: main's
    /// write tracking told (`track::cpu_range`), so that its texture cache uploads the textures
    /// there again. The gather's stores into imported memory leave no write-watch mark: a face the
    /// title makes on the GPU at the load stayed garbage blocks, 2026-11-29.
    Written(Vec<(u64, u64)>),
    /// Exact write-backs: the gather's ring and heads (their mapped addresses) and the gather's
    /// number: the records up to its head written to guest memory, then marked consumed.
    Gather(usize, usize, u64),
}

/// The flips' latency through the port, microseconds, each flip's [all, the walk's part, the
/// executor's, the GPU's]: from the title's hand-over of a flip's submission to the walk's flip,
/// the executor's flip point and the guest thread's commit once the GPU passed it (the stages'
/// lags at the frame's end: the frame's chain but for its first group's own GPU work,
/// NATIVE-DESIGN.md 8). Reported and emptied at each window mark.
/// The walk's part split by the front's stages: [the pre-walk's (the hand-over to its hand-on of
/// the flip's chunk), the records' thread's (from there to its hand-on), the walk's own (from
/// there to the walk's flip)], 0 where a stage gave no stamp.
/// The GPU's part split (diagnosis, 2026-12-04): [to the submission signalling the flip's timeline
/// value (the recording worker and the submission thread), from there to the guest thread's sight
/// of the GPU's pass, the guest thread's actions before the commit (in order: the gathers' dwords
/// first)], and whether the guest thread waited for the GPU there (1) or found it past (0).
static CHAIN_US: parking_lot::Mutex<Vec<[u32; 11]>> = parking_lot::Mutex::new(Vec::new());

fn chain_note(t: [u64; 5], value: u64, seen: u64, waited: bool) {
    let [hand, pre, rec, walked, reached] = t;
    if hand == 0 || walked < hand || reached < walked {
        return;
    }
    let now = super::shadow::hand_clock_ns().max(reached);
    let us = |a: u64, b: u64| ((b - a) / 1000).min(u32::MAX as u64) as u32;
    // (In order between the hand-over and the walk's flip; a missing stamp counts as no time.)
    let pre = pre.clamp(hand, walked);
    let rec = rec.clamp(pre, walked);
    let seen = seen.clamp(reached, now);
    let sub = ::native::exec::submitted_at(value).unwrap_or(reached).clamp(reached, seen);
    let mut v = CHAIN_US.lock();
    if v.len() < 1 << 16 {
        v.push([us(hand, now), us(hand, walked), us(walked, reached), us(reached, now), us(hand, pre), us(pre, rec), us(rec, walked), us(reached, sub), us(sub, seen), us(seen, now), waited as u32]);
    }
}

/// The window's line on the flips' latency (`CHAIN_US`), emptied.
fn chain_report(window: &str) {
    let v = std::mem::take(&mut *CHAIN_US.lock());
    if v.is_empty() {
        return;
    }
    let part = |k: usize| {
        let mut p: Vec<u32> = v.iter().map(|e| e[k]).collect();
        p.sort_unstable();
        let at = |q: f64| p[((p.len() - 1) as f64 * q).round() as usize] as f64 / 1e3;
        (at(0.5), at(0.9), at(0.1), at(1.0))
    };
    let (a, w, x, g) = (part(0), part(1), part(2), part(3));
    let (pw, rt, ow) = (part(4), part(5), part(6));
    let (su, gp, gt) = (part(7), part(8), part(9));
    let waited = v.iter().filter(|e| e[10] != 0).count();
    crate::info!("native exec: window \"{window}\": the flips from the title's hand-over to the GPU's pass (the chain but for the first group's own GPU work) over {} flips: median {:.1} ms (90th percentile {:.1}, 10th {:.1}, most {:.1}); its parts' medians (90th): the walk {:.1} ({:.1}), the executor {:.1} ({:.1}), the GPU {:.1} ({:.1})", v.len(), a.0, a.1, a.2, a.3, w.0, w.1, x.0, x.1, g.0, g.1);
    crate::info!("native exec: window \"{window}\": the chain's walk part by the front's stages, medians (90th): the pre-walk {:.1} ({:.1}), the records' thread {:.1} ({:.1}), the walk itself {:.1} ({:.1})", pw.0, pw.1, rt.0, rt.1, ow.0, ow.1);
    crate::info!("native exec: window \"{window}\": the chain's GPU part, medians (90th): to the flip's submission {:.1} ({:.1}) (the recording worker and the submission thread), the GPU to the guest thread's sight of its pass {:.1} ({:.1}), the guest thread's actions before the commit {:.1} ({:.1}); the guest thread waited for the GPU at {} of {} flips (else it found the GPU past)", su.0, su.1, gp.0, gp.1, gt.0, gt.1, waited, v.len());
}

/// Alone mode's diagnosis: guest effects sent by the executor and made by the guest thread (the
/// first 30 of each logged), and the last time the scheduler's blocked queues were logged.
static GUEST_SENT: AtomicU64 = AtomicU64::new(0);

/// `DS_NATIVE_PROBE_SPIN=<steps>` (a probe): GPU time added before the gathers of the first gather
/// point after each flip (the title's first wait), `Exec::spin`; armed at each flip.
fn probe_spin() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("DS_NATIVE_PROBE_SPIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if n > 0 {
            crate::info!("native exec: DS_NATIVE_PROBE_SPIN={n}: a spin of {n} steps before the gathers of the first gather point after each flip (a probe)");
        }
        n
    })
}
static PROBE_ARMED: AtomicBool = AtomicBool::new(false);
/// Labels read back from the mirror for a wait (alone mode).
static MIRROR_LABELS: AtomicU64 = AtomicU64::new(0);
static GUEST_MADE: AtomicU64 = AtomicU64::new(0);
/// The guest thread's time applying effects (ns, all run): a drain's line tells it apart from its
/// wait for the GPU.
static GUEST_APPLY_NS: AtomicU64 = AtomicU64::new(0);

/// A guest effect's kind, for the guest thread's slow batches' lines.
fn guest_kind(a: &GuestDone) -> usize {
    match a {
        GuestDone::Write(..) => 0,
        GuestDone::Clock(..) => 1,
        GuestDone::Eop(..) => 2,
        GuestDone::Commit(..) => 3,
        GuestDone::Copy(..) => 4,
        GuestDone::Lod(..) => 5,
        GuestDone::WriteBacks(..) => 6,
        GuestDone::SubEnd(..) => 7,
        GuestDone::Written(..) => 8,
        GuestDone::Gather(..) => 9,
    }
}
static ALONE_BLOCK_LOG: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);

/// Alone mode's diagnosis: the first 40 small DMA fills and copies the walk sends for guest memory.
fn alone_dma_log(what: &str, dst: u64, bytes: u64, src: u64) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 40 {
        crate::info!("native exec: alone mode: a DMA {what} of {dst:#x}+{bytes:#x} (source or value {src:#x}) for guest memory");
    }
}

static GUEST_TX: OnceLock<parking_lot::Mutex<std::sync::mpsc::Sender<(u64, Vec<GuestDone>)>>> = OnceLock::new();

/// Alone mode's guest thread: each batch of effects made in order once the executor's timeline
/// semaphore reaches its value.
fn guest_send(dev: ash::Device, sem: ash::vk::Semaphore, v: u64, acts: Vec<GuestDone>) {
    let tx = GUEST_TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<(u64, Vec<GuestDone>)>();
        std::thread::Builder::new()
            .name("native-guest".into())
            .spawn(move || {
                crate::thread::pin_native();
                while let Ok((v, acts)) = rx.recv() {
                    let (sems, vals) = ([sem], [v]);
                    let tw = Instant::now();
                    loop {
                        match unsafe { dev.wait_semaphores(&ash::vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 100_000_000) } {
                            Ok(()) => break,
                            Err(ash::vk::Result::TIMEOUT) if !crate::gpu::shutting_down() => continue,
                            Err(e) => {
                                crate::warn!("native exec: alone mode's guest thread: waiting for the GPU failed ({e:?})");
                                break;
                            }
                        }
                    }
                    let waited = tw.elapsed();
                    let seen = super::shadow::hand_clock_ns();
                    let ta = Instant::now();
                    let mut by_kind = [0u64; 10];
                    let n = GUEST_MADE.fetch_add(1, Ordering::Relaxed);
                    if n < 30 || super::shadow::TIMELINE_ON.load(Ordering::Relaxed) {
                        let what: Vec<String> = acts.iter().map(|a| match a {
                            GuestDone::Write(addr, d) => format!("write {addr:#x} {d:x?}"),
                            GuestDone::Clock(addr) => format!("timestamp {addr:#x}"),
                            GuestDone::Eop(c) => format!("interrupt {c:#x}"),
                            GuestDone::Commit(t, _) => format!("flip commit {t}"),
                            GuestDone::Copy(src, dst, n) => format!("copy {src:#x} to {dst:#x}+{n:#x}"),
                            GuestDone::Lod(buf, _, m) => format!("texture LOD statistics {buf:#x}{}", if m.is_some() { " (measured)" } else { "" }),
                            GuestDone::WriteBacks(_, l, _, _) => format!("{} write-backs ({} bytes)", l.len(), l.iter().map(|e| e.2).sum::<u64>()),
                            GuestDone::SubEnd(q, n) => format!("submission {n} of queue {q:#x} done"),
                            GuestDone::Written(v) => format!("{} written ranges told to main", v.len()),
                            GuestDone::Gather(..) => "the gathered dwords".to_string(),
                        }).collect();
                        crate::info!("native exec: alone mode: the GPU passed {v}: {}", what.join(", "));
                    }
                    for a in acts {
                        let (k, t1) = (guest_kind(&a), Instant::now());
                        match a {
                            GuestDone::Write(addr, data) => {
                                if wb_turn_on() {
                                    wb_turn_count(2, addr, &data);
                                }
                                super::ww::zero_clear(addr, data.len() as u64 * 4, super::ww::ZC_GUEST);
                                crate::gpu::cp::native_guest_write(addr, &data)
                            }
                            GuestDone::Clock(addr) => crate::gpu::cp::native_timestamp(addr),
                            GuestDone::Eop(ctx) => crate::hle::libs::agcdriver::raise_eop(ctx),
                            GuestDone::Commit(t, hand) => {
                                chain_note(hand, v, seen, waited >= Duration::from_micros(20));
                                static COMMIT_LOG: AtomicU64 = AtomicU64::new(0);
                                if COMMIT_LOG.fetch_add(1, Ordering::Relaxed) < 60 {
                                    crate::info!("native exec: alone mode: flip ticket {t} committed (the GPU passed {v})");
                                }
                                crate::hle::libs::videoout::commit_flip(t)
                            }
                            // (Main's stand-in for the hardware counters: every bank reported as
                            // sampled, so the title streams its textures' finer mips.)
                            GuestDone::Gather(ptr, heads, k) => wb_apply(ptr, heads, k, v),
                            GuestDone::SubEnd(q, n) => {
                                {
                                    let mut d = ALONE_DONE.lock();
                                    let e = d.entry(q).or_insert(0);
                                    *e = (*e).max(n);
                                }
                                super::shadow::progress_notify();
                            }
                            GuestDone::Written(v) => {
                                for (b, n) in v {
                                    if super::own() {
                                        super::watch::landed(b, n);
                                    } else {
                                        crate::gpu::track::cpu_range(b, n, None);
                                    }
                                }
                            }
                            GuestDone::WriteBacks(base, list, rel, v) => {
                                if base != 0 {
                                    for (off, a, n) in list {
                                        let src = (base as u64 + off) as *const u32;
                                        let words: Vec<u32> = (0..n / 4).map(|k| unsafe { std::ptr::read_volatile(src.add(k as usize)) }).collect();
                                        if wb_turn_on() {
                                            wb_turn_count(0, a, &words);
                                        }
                                        super::ww::zero_clear(a, n, super::ww::ZC_GUEST);
                                        crate::gpu::cp::native_guest_write(a, &words);
                                    }
                                }
                                rel.fetch_max(v, Ordering::Release);
                            }
                            GuestDone::Lod(buf, reset, measured) => match measured {
                                // (Measured by the native modules: written as main writes its measurements.)
                                Some((slot, p)) => {
                                    let n = (::native::exec::LOD_STATS_BYTES / 4) as usize;
                                    let words: Vec<u32> = (0..n).map(|k| unsafe { std::ptr::read_volatile((p as *const u32).add(k)) }).collect();
                                    if crate::gpu::cp::guest_readable(buf, crate::gpu::lodstats::BUFFER_BYTES) {
                                        let (sampled, by_mip) = unsafe { crate::gpu::lodstats::write_measured(buf, &words, slot, None) };
                                        static LOD_LOG: AtomicU64 = AtomicU64::new(0);
                                        let k = LOD_LOG.fetch_add(1, Ordering::Relaxed);
                                        if k < 4 || k.is_power_of_two() || k % 300 == 0 {
                                            let mips: Vec<String> = by_mip.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(m, c)| format!("{m}:{c}")).collect();
                                            let lr: Vec<u64> = ::native::record::LOD_RECORDS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
                                            let lt: Vec<u64> = rdna::translate::native::LOD_TRANSLATIONS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
                                            crate::info!("native exec: alone mode: GetLodStats #{k} ({buf:#x}): {sampled} of 256 counter banks sampled (finest mip:banks {}; measured by the native modules: {} programs translated measuring, {} pixel stages without as their tests run after them; {} records of measuring programs so far, {} binding {} counted textures)", mips.join(" "), lt[0], lt[1], lr[0], lr[1], lr[2]);
                                        }
                                    } else {
                                        crate::gpu::lodstats::release_slot(slot);
                                    }
                                }
                                None => {
                                    if crate::gpu::cp::guest_readable(buf, crate::gpu::lodstats::BUFFER_BYTES) {
                                        unsafe { crate::gpu::lodstats::report(buf, 1, reset) };
                                    }
                                }
                            },
                            GuestDone::Copy(src, dst, n) => {
                                if crate::gpu::cp::guest_readable(src, n) {
                                    let words: Vec<u32> = (0..n / 4).map(|k| unsafe { std::ptr::read_volatile((src + 4 * k) as *const u32) }).collect();
                                    crate::gpu::cp::native_guest_write(dst, &words);
                                }
                            }
                        }
                        by_kind[k] += t1.elapsed().as_nanos() as u64;
                    }
                    // (Effects of 20 ms or more logged by kind, the first 40.)
                    let applied = ta.elapsed();
                    GUEST_APPLY_NS.fetch_add(applied.as_nanos() as u64, Ordering::Relaxed);
                    // (The hitch census: a long wait for the GPU before the effects (50 ms or more)
                    // and long effects (20 ms or more), the title's reads of GPU results behind
                    // them: loading screens' frames of 0.5-0.8 s had the executor idle, its GPU
                    // busy ~430 ms and these effects 150-400 ms, 2026-12-05.)
                    {
                        use crate::gpu::hitch;
                        let end = hitch::now_us();
                        let mid = end.saturating_sub(applied.as_micros() as u64);
                        if waited >= Duration::from_millis(50) {
                            hitch::note(hitch::Kind::GpuWait, mid.saturating_sub(waited.as_micros() as u64), mid, || format!("the guest thread's wait for the GPU to pass timeline value {v}"));
                        }
                        if applied >= Duration::from_millis(20) {
                            hitch::note(hitch::Kind::Mirror, mid, end, || format!("the guest thread's effects of timeline value {v} (the GPU's results into guest memory)"));
                        }
                    }
                    if applied >= Duration::from_millis(20) {
                        static SLOW: AtomicU64 = AtomicU64::new(0);
                        if SLOW.fetch_add(1, Ordering::Relaxed) < 40 {
                            let names = ["writes", "timestamps", "interrupts", "flip commits", "copies", "LOD statistics", "write-backs", "submissions done", "written ranges told to main", "gathered dwords"];
                            let mut parts: Vec<(u64, &str)> = by_kind.iter().zip(names).filter(|p| *p.0 > 0).map(|(t, n)| (*t, n)).collect();
                            parts.sort_by(|a, b| b.0.cmp(&a.0));
                            let what: Vec<String> = parts.iter().map(|(t, n)| format!("{n} {:.1}", *t as f64 / 1e6)).collect();
                            crate::info!("native exec: alone mode: the guest thread took {:.1} ms over the effects of timeline value {v} (ms: {}), after {:.1} ms waiting for the GPU to pass it", applied.as_secs_f64() * 1e3, what.join(", "), waited.as_secs_f64() * 1e3);
                        }
                    }
                    GUEST_V_DONE.fetch_max(v, Ordering::Release);
                }
            })
            .expect("native guest thread");
        parking_lot::Mutex::new(tx)
    });
    let _ = tx.lock().send((v, acts));
}

fn op_kind(o: &Op) -> usize {
    match o {
        Op::Upload(_) | Op::Take(..) => 0,
        Op::Dispatch(_) => 1,
        Op::Write { .. } => 2,
        Op::Wait { .. } => 3,
        Op::Fill { .. } => 4,
        Op::FastClear(_) => 5,
        Op::ImageFill { .. } => 6,
        Op::SnapMark(_) => 7,
        Op::Copy { .. } => 8,
        Op::Flip(..) => 9,
        Op::Views(..) => 10,
        Op::Barrier => 11,
        Op::Draw(_) => 12,
        Op::End => 13,
        Op::MirrorRelease(_) => 14,
        Op::Guest(_) => 15,
    }
}

/// The executor's totals at its last time report (`Run::report_time`).
#[derive(Clone, Copy)]
struct TimeRep {
    at: Instant,
    flips: u64,
    /// The ops' time by queue and the queues (`XStats::t_queues`).
    queues: [Duration; 8],
    queue_ids: [u32; 8],
    /// The draws and dispatches run so far.
    draws: u64,
    dispatches: u64,
    busy: Duration,
    idle: Duration,
    blocked: Duration,
    wait_ns: u64,
    flush_ns: u64,
    sub_ns: u64,
    sub_jw: u64,
    upload_bytes: u64,
    snap_bytes: u64,
    kinds: [Duration; 16],
    snap_apply: Duration,
    snap_marks: Duration,
    snap_wait: Duration,
    snaps_missed: u64,
    frame_wait: Duration,
    full_barriers: u64,
    light_barriers: u64,
    draw_parts: [Duration; 4],
    /// The takes' parts (`Run::take_op`): the windows due, the looks, the pages listed and
    /// stamped, the copies recorded.
    take_parts: [Duration; 4],
    /// Rendering instances begun, indirect commands, those through the guard pass, looks of the
    /// write watch, takes, the title's reads of GPU results that waited and their microseconds, and
    /// the GPU's time in the executor's command buffers (ns), dispatches joined into runs and the
    /// runs, so far.
    counts: [u64; 34],
}

/// The flips among `ops`.
fn flips_of<'a>(ops: impl IntoIterator<Item = &'a Op>) -> u64 {
    ops.into_iter().filter(|o| matches!(o, Op::Flip(..))).count() as u64
}
/// Set while the executor has queued work none of which can run: it waits for
/// the title's next submissions, which then go past the bound on queued
/// uploads instead of waiting for it (after the first sync of a run at the
/// intro the title waited 120 s, over 256 MiB queued, for an executor whose
/// queues waited on a label of the title's next submission).
static EXEC_STARVED: AtomicBool = AtomicBool::new(false);

/// `DS_NATIVE_EXEC_HASH_ALL=1` (diagnosis, every frame drawn): every page a read range
/// names hashed every frame, as in the compared frame (no static pages kept).
fn hash_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_HASH_ALL").ok().as_deref() == Some("1"))
}

/// Every frame drawn: the walk's change detector is the guest write watch (`ww`) unless
/// `DS_NATIVE_EXEC_WW=0`: a read range's pages hashed are those written since it last looked and
/// those never hashed, for spans of `WW_MIN_PAGES` or more (smaller ones hashed whole).
/// Every frame drawn: the executor's own pages (its work wrote them) that the CPU wrote since, by
/// the write watch, and not its work in this frame, read from guest memory again where the walk
/// meets them (`DS_NATIVE_EXEC_OWN_WW=0` off). Kept as its own until a sync, the zero-fill
/// kernel's pages (d5c64cacc06f6307) stayed zeros where the CPU had written the load's data into
/// them, and the gate's scene came out as screen-wide triangles from ~10 flips after each sync;
/// with this the load's pictures converge on main's (runs -184638, -185144). Not exact: the OS's
/// marks stay until main takes them, so a page the CPU wrote before the executor's work did may
/// be read again too (main's copy of that work's output then).
fn own_ww() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| continuous() && std::env::var("DS_NATIVE_EXEC_OWN_WW").ok().as_deref() != Some("0"))
}

fn ww_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| continuous() && std::env::var("DS_NATIVE_EXEC_WW").ok().as_deref() != Some("0"))
}
const WW_MIN_PAGES: u64 = 64;

/// `DS_NATIVE_EXEC_DRIFT=<k>` (diagnosis, every frame drawn): every k flips a check of the
/// next frame with no sync before it, what the executor's own state got wrong since the last
/// hold (each hold ends synced).
/// `DS_NATIVE_EXEC_DRIFT_ON_BAD=<n>`: up to n drift checks, each when the comparison sees a
/// picture go wrong after right ones (`compare::BAD_ONSET`).
fn drift_on_bad() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DRIFT_ON_BAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// `DS_NATIVE_EXEC_DRIFT_ON_BAD_FROM=<flip>`: no such check before the title's flip `<flip>` (the
/// load's end's bad pairs then leave the checks to gameplay's).
/// How long the title waits for a check's reply (`DS_NATIVE_EXEC_CHECK_WAIT_S`, default 25; the
/// executor's own limit 5 s less). A gameplay check took longer than 25 s, runs -204954 to -210410.
fn check_wait() -> Duration {
    static N: OnceLock<u64> = OnceLock::new();
    Duration::from_secs(*N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_CHECK_WAIT_S").ok().and_then(|v| v.parse().ok()).filter(|&n: &u64| n >= 10).unwrap_or(25)))
}

/// `DS_NATIVE_EXEC_CHECK_NO_IMAGE_SYNC=1` (diagnosis, every frame drawn): a check's images not filled
/// again from main's cache after it (its own pages and labels still are): the executor goes on
/// with its own images, and the check spares the copies through host memory.
fn check_no_image_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_CHECK_NO_IMAGE_SYNC").ok().as_deref() == Some("1"))
}

fn drift_on_bad_from() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DRIFT_ON_BAD_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// `DS_NATIVE_EXEC_CHECK_INPUTS=<hash>,...` (diagnosis): programs (their full hash, or its top 32
/// bits) whose read-only inputs a check compares, beside the most differing writers'.
fn check_inputs() -> &'static [u64] {
    static V: OnceLock<Vec<u64>> = OnceLock::new();
    V.get_or_init(|| std::env::var("DS_NATIVE_EXEC_CHECK_INPUTS").unwrap_or_default().split([',', '+']).filter_map(|s| u64::from_str_radix(s.trim(), 16).ok()).collect())
}

/// `DS_NATIVE_EXEC_SYNC_ON_BAD=<n>`: see `Front::flip`.
fn sync_on_bad() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SYNC_ON_BAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
static SYNC_ONSETS: AtomicU64 = AtomicU64::new(0);
fn sync_on_bad_alt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SYNC_ON_BAD_ALT").ok().as_deref() == Some("1"))
}

/// The control command `native sync <k>` (`request_sync`): k, taken at the walk's next flip.
static SYNC_REQ: AtomicU64 = AtomicU64::new(0);
/// The walk's flip at which the drift check `native sync` asked for is made.
static DRIFT_AT: AtomicU64 = AtomicU64::new(0);

/// The control command `native sync <k>`: a sync at the walk's next flip, then a drift check k
/// flips after it.
pub fn request_sync(k: u64) {
    SYNC_REQ.store(k.max(1), Ordering::Relaxed);
}

/// The control command `native drift` (`request_drift`): a drift check of the frame after the
/// walk's next flip, with no sync before it: what the executor's own state holds wrong then (a
/// fault already under way, a gate run's `DRIFT_AT_STATE`).
static DRIFT_REQ: AtomicBool = AtomicBool::new(false);

pub fn request_drift() {
    DRIFT_REQ.store(true, Ordering::Relaxed);
}

/// `DS_NATIVE_EXEC_LOG_SKIPS=<n>` (diagnosis): see `Front::draw_end`.
fn log_skips() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_LOG_SKIPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
static SKIP_LOGS: AtomicU64 = AtomicU64::new(0);

/// `DS_NATIVE_EXEC_TRACE_TARGET=<hex base>` (diagnosis, every frame drawn): from the walk's flip
/// `DS_NATIVE_EXEC_TRACE_TARGET_FROM` on, at most `DS_NATIVE_EXEC_TRACE_TARGET_N` lines (300) of
/// what touches that surface: its fast clears, the fills reaching its base and the draws into it
/// (programs, blend, write mask, format).
fn trace_target() -> (u64, u64, u64) {
    // (`native tracetarget <hex base>`: that surface from the walk's next flip, 300 lines.)
    let asked = TRACE_TARGET_ASKED.load(Ordering::Relaxed);
    if asked != 0 {
        // (Its lines `DS_NATIVE_EXEC_TRACE_TARGET_N` too, 300 by default.)
        static N: OnceLock<u64> = OnceLock::new();
        let n = *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_TARGET_N").ok().and_then(|v| v.parse().ok()).unwrap_or(300));
        return (asked, TRACE_TARGET_ASKED_FROM.load(Ordering::Relaxed), n);
    }
    static V: OnceLock<(u64, u64, u64)> = OnceLock::new();
    *V.get_or_init(|| {
        let base = std::env::var("DS_NATIVE_EXEC_TRACE_TARGET").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0);
        let from = std::env::var("DS_NATIVE_EXEC_TRACE_TARGET_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let n = std::env::var("DS_NATIVE_EXEC_TRACE_TARGET_N").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        (base, from, n)
    })
}
static TRACE_TARGET_LINES: AtomicU64 = AtomicU64::new(0);
static TRACE_TARGET_ASKED: AtomicU64 = AtomicU64::new(0);
static TRACE_TARGET_ASKED_FROM: AtomicU64 = AtomicU64::new(0);
static TRACE_TARGET_REQ: AtomicU64 = AtomicU64::new(0);

/// `native tracetarget <hex base>` (control): the trace target from the walk's next flip.
pub fn request_trace_target(base: u64) {
    TRACE_TARGET_REQ.store(base, Ordering::Relaxed);
}
/// The draws into the traced target since the walk's last flip, by (vs, ps, CB_BLEND, mask),
/// with their count and the first one's order among them (`trace_target`, summed a flip).
static TRACE_TARGET_SUM: parking_lot::Mutex<Vec<(u64, u64, u32, u8, u32, u32)>> = parking_lot::Mutex::new(Vec::new());
static TRACE_TARGET_SEQ: AtomicU64 = AtomicU64::new(0);

/// Whether a trace-target line may be written now (the walk at `flips`).
fn trace_target_on(flips: u64) -> bool {
    let (base, from, n) = trace_target();
    base != 0 && flips >= from && TRACE_TARGET_LINES.fetch_add(1, Ordering::Relaxed) < n
}

/// `DS_NATIVE_PRESSURE_VRAM_PCT=<n>` (diagnosis): memory pressure while the process's video memory
/// is above n% of its budget (90 by default; past 100 never for video memory).
fn pressure_vram_pct() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_PRESSURE_VRAM_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(90))
}

/// `DS_NATIVE_ROOM_VRAM_PCT=<n>`: below n% of the budget video memory has room (default 75; the
/// image slabs' free bytes not counted, `EXEC_SLAB_FREE`): unused images are not given back (0:
/// given back after 300 flips as before 2026-12-06).
fn room_vram_pct() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_ROOM_VRAM_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(75))
}

/// `DS_NATIVE_IMAGE_CENSUS=1` (diagnosis): every 400 flips, the executor's images by kind
/// (`Reg::census_line`).
fn image_census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_IMAGE_CENSUS").ok().as_deref() == Some("1"))
}

fn evict_keep() -> Option<u64> {
    static N: OnceLock<Option<u64>> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_EVICT_KEEP").ok().and_then(|v| v.parse().ok()))
}

fn depth_watch() -> (u64, u64) {
    static V: OnceLock<(u64, u64)> = OnceLock::new();
    *V.get_or_init(|| {
        let b = std::env::var("DS_NATIVE_EXEC_DEPTH_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0);
        let f = std::env::var("DS_NATIVE_EXEC_DEPTH_WATCH_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        (b, f)
    })
}

/// `DS_NATIVE_EXEC_NAN_WATCH_EVERY=<n>` (diagnosis): the NaN watch reads its volumes back at every
/// n-th flip only (default 1: every flip; three fog volumes at every flip held the game at ~3
/// flips a second, run -120300).
fn nan_watch_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_NAN_WATCH_EVERY").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1).max(1))
}

/// `DS_NATIVE_EXEC_NAN_WATCH_NEG=1` (diagnosis): the watch's computed-bad texels include those with a
/// negative colour channel (below -1/1024: a light's in-scattering cannot be negative).
fn nan_watch_neg() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_NAN_WATCH_NEG").ok().as_deref() == Some("1"))
}

fn nan_watch() -> &'static [u64] {
    static V: OnceLock<Vec<u64>> = OnceLock::new();
    V.get_or_init(|| std::env::var("DS_NATIVE_EXEC_NAN_WATCH").unwrap_or_default().split(['+', ',']).filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).collect())
}
/// The walk's rule by part, for the flip log (`DS_NATIVE_EXEC_FLIPLOG`): the write watch's looks
/// (time, calls), the pages hashed (time, pages), the own pages' handling (time).
static WALK_WW_NS: AtomicU64 = AtomicU64::new(0);
static WALK_WW_N: AtomicU64 = AtomicU64::new(0);
static WALK_HASH_NS: AtomicU64 = AtomicU64::new(0);
static WALK_HASH_PAGES: AtomicU64 = AtomicU64::new(0);
static WALK_OWN_NS: AtomicU64 = AtomicU64::new(0);
/// Of the pages hashed: those of small spans (hashed whole) and those the write watch marked.
static WALK_HASH_SMALL: AtomicU64 = AtomicU64::new(0);
static WALK_HASH_MARKED: AtomicU64 = AtomicU64::new(0);
/// The rest of the rule's reads: the spans worked out (the own and checked pages' gaps), the
/// large spans' pages looked at one by one against the write watch's marks and the hashes known
/// (time, pages), the hashes judged after hashing (time).
static WALK_SPANS_NS: AtomicU64 = AtomicU64::new(0);
static WALK_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static WALK_SCAN_PAGES: AtomicU64 = AtomicU64::new(0);
static WALK_JUDGE_NS: AtomicU64 = AtomicU64::new(0);
/// The flip log's marked pages hashed by their owning allocator (id: pages), and how many of them
/// were the executor's own once (`OWN_RETURNED`'s pages, `Rule::returned`).
static WALK_MARKED_OWNERS: parking_lot::Mutex<Option<HashMap<u8, u64>>> = parking_lot::Mutex::new(None);

/// `DS_NATIVE_EXEC_OWN_MEMO=0`: own ranges handed to a submission's snapshots at every read, as
/// before the memo (`Front::own_to_snaps`).
fn own_memo_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_OWN_MEMO").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_EXEC_WATCH_WRITE=<hex address>` (diagnosis).
fn watch_write() -> Option<u64> {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_NATIVE_EXEC_WATCH_WRITE").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()))
}

/// `DS_NATIVE_EXEC_NAN_WATCH_R=1`: the watch counts (and its rise is) the texels NaN in some of
/// their channels but not all.
fn nan_watch_r_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_NAN_WATCH_R").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_EXEC_NAN_WATCH_HOT=<exponent>` (diagnosis): the watch's huge halves are those of that
/// biased exponent or more (27 by default: 4096 or more), the alpha channels left out below 27 (a
/// history's alpha holds counts); the first flip with any of them dumps the next frame and starts
/// the traced programs (`DS_NATIVE_EXEC_TRACE_AT_NAN=1`): the rainbow fault's onset in a temporal
/// history, finite garbage (NATIVE-FINDINGS.md 2026-12-04 evening).
fn nan_watch_hot() -> u16 {
    static N: OnceLock<u16> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_NAN_WATCH_HOT").ok().and_then(|v| v.parse().ok()).unwrap_or(27))
}
static HOT_SEEN: AtomicBool = AtomicBool::new(false);

/// `DS_NATIVE_EXEC_NAN_WATCH_CLEAR=<hex base>+...` (diagnosis, with `_HOT` below 27): at the hot
/// texels' first sight those images are cleared instead of the next frame dumped, and again at a
/// return after the 12 flips that follow (five clears at most), the watch at every flip in those
/// 12: garbage back at once is fed every frame, garbage gone for good entered once.
fn nan_watch_clear() -> &'static [u64] {
    static V: OnceLock<Vec<u64>> = OnceLock::new();
    V.get_or_init(|| std::env::var("DS_NATIVE_EXEC_NAN_WATCH_CLEAR").unwrap_or_default().split(['+', ',']).filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).collect())
}
/// The watch's clears so far, and the flip until which it watches every flip (`nan_watch_clear`).
static NAN_CLEARS: AtomicU64 = AtomicU64::new(0);
static NAN_DENSE_TO: AtomicU64 = AtomicU64::new(0);
/// The flip at which the NaN watch saw the rise (0: none yet), for the walk's drift check.
static NAN_ONSET: AtomicU64 = AtomicU64::new(0);
static NAN_ONSET_SENT: AtomicBool = AtomicBool::new(false);

fn drift() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_DRIFT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// `DS_NATIVE_PRESENT_WAIT=1` (diagnosis): the executor waits for its work before each shared
/// copy.
fn present_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PRESENT_WAIT").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_EXEC_FLIPLOG=<flip>` (diagnosis): from the title's flip `<flip>` for 40 flips,
/// both sides of every flip logged: the title's wait for the executor and how it ended, the
/// executor's receipt of flips, each flip it finishes (its busy and idle time since the last)
/// and its waits for snapshots of 20 ms or more.
fn fliplog_from() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let asked = FLIPLOG_AT.load(Ordering::Relaxed);
    if asked > 0 {
        return asked;
    }
    *N.get_or_init(|| std::env::var("DS_NATIVE_EXEC_FLIPLOG").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// `native fliplog` (control): the flip log from the walk's next flip (`request_fliplog`), the
/// walk's flip count read there.
static FLIPLOG_AT: AtomicU64 = AtomicU64::new(0);
static FLIPLOG_REQ: AtomicBool = AtomicBool::new(false);

pub fn request_fliplog() {
    FLIPLOG_REQ.store(true, Ordering::Relaxed);
}

/// `native gpuprofile` (control): a GPU profile of the executor's next flip but one
/// (`gpu_profile_flip`).
pub fn request_gpu_profile() {
    GPROF_REQ.store(true, Ordering::Relaxed);
}

static GPROF_REQ: AtomicBool = AtomicBool::new(false);
/// The flip `native gpuprofile` asked for (0: none).
static GPROF_AT: AtomicU64 = AtomicU64::new(0);

/// `native dumpframe` (control): the next frame's images dumped (`Reg::frame_dump_tick`).
static FRAME_DUMP_REQ: AtomicBool = AtomicBool::new(false);

/// `native clearimage <hex base>+...` (control, diagnosis): every executor image at those bases
/// cleared at the executor's next flip (`Reg::frame_dump_tick`): a temporal history's garbage
/// gone for good or back at once tells a one-time entry from a source fed every frame.
static CLEAR_IMAGES_REQ: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());

pub fn request_clear_images(bases: Vec<u64>) {
    CLEAR_IMAGES_REQ.lock().extend(bases);
}

pub(super) fn take_clear_images_request() -> Vec<u64> {
    std::mem::take(&mut *CLEAR_IMAGES_REQ.lock())
}

pub fn request_frame_dump() {
    FRAME_DUMP_REQ.store(true, Ordering::Relaxed);
}

/// `native watchfrom` (control): the traces (`DS_NATIVE_EXEC_TRACE`) and the NaN watch
/// (`DS_NATIVE_EXEC_NAN_WATCH`) start at the executor's next flip, whatever their `_FROM` says: a
/// gate state's flip differs from run to run.
pub fn request_watch_from() {
    WATCH_FROM_REQ.store(true, Ordering::Relaxed);
}

static WATCH_FROM_REQ: AtomicBool = AtomicBool::new(false);

/// The NaN watch's first flip (`native watchfrom`, else `DS_NATIVE_EXEC_DEPTH_WATCH_FROM`).
fn nan_watch_from() -> u64 {
    match super::images::WATCH_FROM.load(Ordering::Relaxed) {
        0 => depth_watch().1,
        w => w,
    }
}

/// `native syncups` (control; diagnosis, alone mode): from now on each upload and each wait's
/// snapshot first lets the work before it finish and its effects (write-backs) reach guest memory,
/// then reads guest memory (`Run::drain_guest`): uploads that cannot bring guest memory's older
/// copies of the GPU's results over the executor's. Slow: a test of that cause, not a mode.
pub fn request_sync_ups() {
    SYNC_UPS.store(true, Ordering::Relaxed);
}

static SYNC_UPS: AtomicBool = AtomicBool::new(false);

/// The last timeline value whose guest effects were sent, and the last the guest thread made.
/// The executor thread's host thread id (the guest profiler samples it with `DS_PROFILE_EXEC=1`).
pub static EXEC_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static LAST_SENT_V: AtomicU64 = AtomicU64::new(0);
static GUEST_V_DONE: AtomicU64 = AtomicU64::new(0);

pub(super) fn take_frame_dump_request() -> bool {
    FRAME_DUMP_REQ.swap(false, Ordering::Relaxed)
}

/// Set while the title's flips are in `fliplog_from`'s window.
static FLIPLOG_ON: AtomicBool = AtomicBool::new(false);

/// `DS_NATIVE_EXEC_TRACE_READ=1` and `DS_NATIVE_EXEC_STENCIL_PROBE=1`, read once (they were
/// looked up in the environment at every dispatch and draw).
fn trace_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS_NATIVE_EXEC_TRACE_READ").ok().as_deref(), Some("1") | Some("2")))
}

/// `DS_NATIVE_EXEC_TRACE_READ=2`: the traced dispatches' buffer inputs and load words alone (no
/// image read back, which slowed the executor to 0.1-0.3 flips a second for two traced fog
/// programs, run -065803), up to 400 dispatches.
fn trace_read_light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_TRACE_READ").ok().as_deref() == Some("2"))
}

fn stencil_probe_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_STENCIL_PROBE").ok().as_deref() == Some("1"))
}

/// The machine's physical memory in MiB (None if unknown).
fn total_phys_mib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullTotalPhys >> 20)
}

/// The machine's available physical memory and available commit in MiB
/// (None if unknown).
fn avail_mib() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some((m.ullAvailPhys >> 20, m.ullAvailPageFile >> 20))
}

/// How long the title waits for the executor before dropping (`THROTTLE_AFTER`
/// while every frame is drawn).
fn give_up_after() -> Duration {
    if continuous() {
        THROTTLE_AFTER
    } else {
        FORCE_AFTER
    }
}

static QUEUED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Every frame drawn: the executor's image memory and its mirror's bound pages in bytes, set at
/// its flips for the memory thread's report.
static EXEC_IMAGE_BYTES: AtomicU64 = AtomicU64::new(0);
/// The executor's images over main's memory (`exec::shares_textures`), bytes.
static EXEC_SHARED_BYTES: AtomicU64 = AtomicU64::new(0);
static EXEC_MIRROR_BYTES: AtomicU64 = AtomicU64::new(0);
/// The mirror's bound pages by their owner (`engine::owner`), bytes, counted every 300 flips.
static EXEC_MIRROR_OWNERS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
/// The mirror's blocks of device memory (`Mirror::held_bytes`), bytes.
static EXEC_MIRROR_HELD: AtomicU64 = AtomicU64::new(0);
/// The sparse written-bit map's pages bound (`MarksMap::bytes`), bytes; u64::MAX: dense.
static EXEC_MARKS_BOUND: AtomicU64 = AtomicU64::new(u64::MAX);
/// The executor's image blocks' bytes, its imports of main's memory (count, bytes) and the
/// dedicated images' count, for the memory line (`ImageArena::census`).
static EXEC_IMG_CENSUS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The executor's image slabs (`ImageArena`): bytes given out, slabs taken from the helper, made
/// on the executor's thread, freed empty; and the images made with fewer levels than their T#s
/// name, the uploads and stores past their chain left out (`images::chain_levels`).
static EXEC_SLABS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// The image slabs' free bytes (made and not given out): room for the next images, which take
/// them first, so the room's check (`room_vram_pct`) does not count them as used. Counted, the
/// holes textures given back left kept a walk past 75% of the budget, and textures kept going
/// for nothing: no slab is freed until it is empty (run -032732: 795 given back, 2.9 GB free in
/// the slabs at its end).
static EXEC_SLAB_FREE: AtomicU64 = AtomicU64::new(0);

/// Every frame drawn: the title's flip (plus one; 0: never) at which the walk last read or wrote
/// each 64 KiB of the span (`Front::take`, its CP writes, fills and copies): the executor gives
/// back the mirror's pages untouched for long (`Run::mirror_trim`). And the walk's flip now.
static TOUCH: OnceLock<Vec<std::sync::atomic::AtomicU32>> = OnceLock::new();
static WALK_FLIP: AtomicU64 = AtomicU64::new(0);
const TOUCH_SHIFT: u32 = 16;

fn touch_map() -> &'static [std::sync::atomic::AtomicU32] {
    TOUCH.get_or_init(|| (0..((SPAN_END - SPAN_BASE) >> TOUCH_SHIFT)).map(|_| std::sync::atomic::AtomicU32::new(0)).collect())
}

/// Guest bytes [a, b) touched by the walk at its flip now (`TOUCH`).
fn mark_touch(a: u64, b: u64) {
    if !mirror_trim_on() {
        return;
    }
    let (a, b) = (a.max(SPAN_BASE), b.min(SPAN_END));
    if b <= a {
        return;
    }
    let t = touch_map();
    let f = (WALK_FLIP.load(Ordering::Relaxed) + 1) as u32;
    for g in ((a - SPAN_BASE) >> TOUCH_SHIFT)..=((b - 1 - SPAN_BASE) >> TOUCH_SHIFT) {
        let e = &t[g as usize];
        if e.load(Ordering::Relaxed) != f {
            e.store(f, Ordering::Relaxed);
        }
    }
}

/// The mirror's pages the executor proposes to give back, with the walk's flip (plus one) then
/// (`Run::mirror_trim`; confirmed by the walk at its next submission, `Front::begin`).
static MIRROR_PROPOSED: parking_lot::Mutex<Vec<(u64, Vec<u64>)>> = parking_lot::Mutex::new(Vec::new());

/// The mirror's pages proposed for giving back that the walk kept for holding the executor's
/// results (`Front::begin`).
static MIRROR_KEPT_OWN: AtomicU64 = AtomicU64::new(0);

/// Every frame drawn: the mirror's pages the walk has not touched for long given back
/// (`DS_NATIVE_EXEC_MIRROR_TRIM=0`: kept). Off at first: at the gate it unbound ~84,000 pages
/// (5 GB) in a run and saved nothing, the walk then touching whole heaps of up to 256 MiB, run
/// -203953. With the takes at execution (ranges of at most 64 MiB) and the mirror's new pages
/// taken from its fullest block, at an 8 GB card's budget its blocks held 2.7-2.8 GB against
/// 3.9-4.2 and video memory peaked 10.3-10.5 GB against 11.5-12.3, rates and hitches alike,
/// the pictures right, runs -201812 to -202551. (A page given back is copied in again at its
/// next take, `Op::MirrorRelease`: one holding the GPU's results is kept.)
fn mirror_trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| continuous() && std::env::var("DS_NATIVE_EXEC_MIRROR_TRIM").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_WS_CENSUS=1` (diagnosis): with each memory line, this process's working set by
/// part: the guest's span (its shared pages apart), the modules' images, mapped files and the
/// other private memory, with its largest allocations by resident MiB (`K32QueryWorkingSet`,
/// then `VirtualQuery` a region at a time; ~35 MB of entries read at a 17 GB working set).
fn ws_census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WS_CENSUS").ok().as_deref() == Some("1"))
}

fn ws_census() -> String {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_IMAGE, MEM_MAPPED};
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let t0 = Instant::now();
    let mut buf: Vec<usize> = vec![0; 1 << 16];
    let mut tries = 0;
    let n = loop {
        let ok = unsafe { K32QueryWorkingSet(GetCurrentProcess(), buf.as_mut_ptr() as *mut core::ffi::c_void, (buf.len() * std::mem::size_of::<usize>()).min(u32::MAX as usize) as u32) };
        let n = buf[0];
        if ok != 0 {
            break n;
        }
        tries += 1;
        if tries > 4 || n == 0 {
            return "not read".to_string();
        }
        buf = vec![0; n + n / 8 + 4096];
    };
    let n = n.min(buf.len() - 1);
    let mut pages: Vec<usize> = buf[1..=n].to_vec();
    drop(buf);
    pages.sort_unstable_by_key(|e| e & !0xfff);
    let (gb, ge) = (crate::mem::GUEST_BASE as usize, crate::mem::GUEST_END as usize);
    let mut guest = [0u64; 2];
    let mut by_owner = [0u64; 256];
    let mut kinds = [0u64; 3];
    let mut by_alloc: HashMap<usize, (u64, usize)> = HashMap::default();
    let mut region = (0usize, 0usize, 0u32, 0usize);
    for &e in &pages {
        let a = e & !0xfff;
        if a >= gb && a < ge {
            guest[((e >> 8) & 1) as usize] += 1;
            by_owner[crate::engine::owner(a as u64) as usize] += 1;
            continue;
        }
        if !(a >= region.0 && a < region.1) {
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            region = if unsafe { VirtualQuery(a as *const core::ffi::c_void, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                (a, a + 4096, 0, a)
            } else {
                (m.BaseAddress as usize, m.BaseAddress as usize + m.RegionSize, m.Type, m.AllocationBase as usize)
            };
        }
        let k = if region.2 == MEM_IMAGE { 0 } else if region.2 == MEM_MAPPED { 1 } else { 2 };
        kinds[k] += 1;
        if k == 2 {
            let x = by_alloc.entry(region.3).or_insert((0, 0));
            x.0 += 1;
            x.1 = x.1.max(region.1 - region.3);
        }
    }
    let mib = |p: u64| p * 4096 >> 20;
    let mut top: Vec<(usize, (u64, usize))> = by_alloc.into_iter().collect();
    top.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    let n_allocs = top.len();
    let tops = top.iter().take(10).map(|(b, (p, span))| format!("{b:#x} {} MiB of {} MiB", mib(*p), span >> 20)).collect::<Vec<_>>().join(", ");
    // The guest's resident pages by the engine allocator owning their MiB (0: none, its pages
    // free in the engine's table or outside it).
    let names = crate::engine::names();
    let mut owners: Vec<(usize, u64)> = by_owner.iter().enumerate().filter(|x| *x.1 > 0).map(|(i, &p)| (i, p)).collect();
    owners.sort_by_key(|x| std::cmp::Reverse(x.1));
    let owners = owners.iter().take(14).map(|(i, p)| format!("{} {} MiB", names.get(&(*i as u8)).cloned().unwrap_or_else(|| if *i == 0 { "none".into() } else { format!("id {i}") }), mib(*p))).collect::<Vec<_>>().join(", ");
    format!(
        "{} MiB in {} pages: the guest's span {} MiB ({} MiB of it shared; by the engine's owner: {}), the modules' images {} MiB, mapped files {} MiB, other private memory {} MiB in {} allocations (the largest by resident MiB, with the span reached: {}); read in {:.0} ms",
        mib(n as u64), n, mib(guest[0] + guest[1]), mib(guest[1]), owners, mib(kinds[0]), mib(kinds[1]), mib(kinds[2]), n_allocs, tops, t0.elapsed().as_secs_f64() * 1e3
    )
}

/// Every 10 s with the memory line: this process's CPU by thread over the period, the threads
/// grouped by their names with the digits taken out (the title's by theirs; the driver's and
/// Windows' own have none), the busiest first, in ms a second (`QueryThreadCycleTime`: cycles,
/// which other programs' load moves far less than rates).
#[derive(Default)]
struct ThreadCensus {
    last: HashMap<u32, (String, u64)>,
    at: Option<Instant>,
}

impl ThreadCensus {
    fn take(&mut self) -> Option<String> {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
        use windows_sys::Win32::System::Threading::{GetCurrentProcessId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
        use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;
        let pid = unsafe { GetCurrentProcessId() };
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snap == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut tids = Vec::new();
        let mut e: THREADENTRY32 = unsafe { std::mem::zeroed() };
        e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        if unsafe { Thread32First(snap, &mut e) } != 0 {
            loop {
                if e.th32OwnerProcessID == pid {
                    tids.push(e.th32ThreadID);
                }
                if unsafe { Thread32Next(snap, &mut e) } == 0 {
                    break;
                }
            }
        }
        unsafe { CloseHandle(snap) };
        let first = self.at.is_none();
        let secs = self.at.map_or(1.0, |t| t.elapsed().as_secs_f64().max(0.1));
        self.at = Some(Instant::now());
        let mut now: HashMap<u32, (String, u64)> = HashMap::default();
        let mut groups: HashMap<String, (u64, u32)> = HashMap::default();
        for tid in tids {
            let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
            if h.is_null() {
                continue;
            }
            let mut c = 0u64;
            let ok = unsafe { QueryThreadCycleTime(h, &mut c) } != 0;
            unsafe { CloseHandle(h) };
            if !ok {
                continue;
            }
            let (name, before) = match self.last.get(&tid) {
                Some((n, b)) => (n.clone(), *b),
                None => {
                    let d = crate::guestprof::thread_description(tid);
                    let n: String = if d.is_empty() { "(no name)".into() } else { d.chars().map(|ch| if ch.is_ascii_digit() { '#' } else { ch }).collect() };
                    (n, 0)
                }
            };
            let g = groups.entry(name.clone()).or_insert((0, 0));
            g.0 += c.saturating_sub(before);
            g.1 += 1;
            now.insert(tid, (name, c));
        }
        self.last = now;
        if first {
            return None;
        }
        let mut v: Vec<(String, (u64, u32))> = groups.into_iter().filter(|x| x.1 .0 > 0).collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
        let all: u64 = v.iter().map(|x| x.1 .0).sum();
        let per_s = |c: u64| crate::gpu::threadcpu::ms(c) / secs;
        Some(format!(
            "over {secs:.0} s, {:.0} ms a second in all: {}",
            per_s(all),
            v.iter().take(16).map(|(n, (c, k))| format!("{n} {:.0} ({k})", per_s(*c))).collect::<Vec<_>>().join(", ")
        ))
    }
}

/// With the working set's census (`DS_NATIVE_WS_CENSUS=1`): this process's committed private
/// memory (what counts against the PC's commit limit), the guest's span by the engine's owner of
/// each MiB and the rest by allocation (`VirtualQuery` over the whole address space).
fn commit_census() -> String {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_PRIVATE};
    let t0 = Instant::now();
    let (gb, ge) = (crate::mem::GUEST_BASE as usize, crate::mem::GUEST_END as usize);
    let mut by_owner = [0u64; 256];
    let mut guest = 0u64;
    let mut other = 0u64;
    let mut by_alloc: HashMap<usize, u64> = HashMap::default();
    // (The rest by protection: no access (address space Windows charges for video memory's
    // backing, among others), read-write, other.)
    let mut by_prot = [0u64; 3];
    let mut prot_vals: HashMap<u32, (u64, u32)> = HashMap::default();
    let mut a = 0x10000usize;
    let mut regions = 0u64;
    while a < 0x7fff_ffff_0000 {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const core::ffi::c_void, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        regions += 1;
        let (lo, hi) = (m.BaseAddress as usize, m.BaseAddress as usize + m.RegionSize);
        if m.State == MEM_COMMIT && m.Type == MEM_PRIVATE {
            // The guest's part MiB by MiB for its owner, the rest by its allocation.
            let (g0, g1) = (lo.max(gb), hi.min(ge));
            if g0 < g1 {
                let mut x = g0;
                while x < g1 {
                    let e = ((x & !0xfffff) + 0x100000).min(g1);
                    by_owner[crate::engine::owner(x as u64) as usize] += (e - x) as u64;
                    guest += (e - x) as u64;
                    x = e;
                }
            }
            let outside = (hi - lo) as u64 - (g1.saturating_sub(g0)) as u64;
            if outside > 0 {
                other += outside;
                *by_alloc.entry(m.AllocationBase as usize).or_insert(0) += outside;
                by_prot[if m.Protect == windows_sys::Win32::System::Memory::PAGE_NOACCESS { 0 } else if m.Protect == windows_sys::Win32::System::Memory::PAGE_READWRITE { 1 } else { 2 }] += outside;
                let pv = prot_vals.entry(m.Protect).or_insert((0, 0));
                pv.0 += outside;
                pv.1 += 1;
            }
        }
        if hi <= a {
            break;
        }
        a = hi;
    }
    let mib = |b: u64| b >> 20;
    let names = crate::engine::names();
    let mut owners: Vec<(usize, u64)> = by_owner.iter().enumerate().filter(|x| *x.1 >= 1 << 20).map(|(i, &b)| (i, b)).collect();
    owners.sort_by_key(|x| std::cmp::Reverse(x.1));
    let owners = owners.iter().take(14).map(|(i, b)| format!("{} {} MiB", names.get(&(*i as u8)).cloned().unwrap_or_else(|| if *i == 0 { "none".into() } else { format!("id {i}") }), mib(*b))).collect::<Vec<_>>().join(", ");
    let mut top: Vec<(usize, u64)> = by_alloc.into_iter().collect();
    top.sort_by_key(|x| std::cmp::Reverse(x.1));
    let n_allocs = top.len();
    let tops = top.iter().take(10).map(|(b, n)| format!("{b:#x} {} MiB", mib(*n))).collect::<Vec<_>>().join(", ");
    let mut pv: Vec<(u32, (u64, u32))> = prot_vals.into_iter().collect();
    pv.sort_by_key(|x| std::cmp::Reverse(x.1 .0));
    let prots = pv.iter().take(5).map(|(p, (b, n))| format!("{p:#x} {} MiB in {n}", mib(*b))).collect::<Vec<_>>().join(", ");
    format!(
        "{} MiB committed private: the guest's span {} MiB (by the engine's owner: {}), the rest {} MiB in {} allocations ({} MiB no access, {} read-write, {} other; by protection: {}; the largest: {}); {} regions read in {:.0} ms",
        mib(guest + other), mib(guest), owners, mib(other), n_allocs, mib(by_prot[0]), mib(by_prot[1]), mib(by_prot[2]), prots, tops, regions, t0.elapsed().as_secs_f64() * 1e3
    )
}

/// `DS_NATIVE_WS_MAX_MIB=<n>` (test runs beside other programs, census.sh sets it): this
/// process's working set held to at most n MiB, a hard maximum (`SetProcessWorkingSetSizeEx`):
/// past it Windows takes this process's own least recently used pages out (to the standby list,
/// in memory until another program needs it, or compressed), not other programs'. The memory
/// thread's governor (`WsGov`) lowers it while the PC is short of memory.
fn set_ws_max(mib: u64) -> Result<(), String> {
    use windows_sys::Win32::System::Memory::{SetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MAX_ENABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let ok = unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), 256 << 20, (mib as usize) << 20, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE) };
    if ok != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().to_string())
    }
}

/// The working set's cap now (0: none), its lowest, and how many times the governor moved it.
static WS_CAP: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// The working set's governor (the user, 2026-12-06 evening: the runs go on and measure while the
/// user's other programs use the PC, and the suite's stops for free memory stood in the way; a
/// 16 GB PC, most players', has less to spare). On by default, its ceiling the PC's memory
/// (`DS_NATIVE_WS_MAX_MIB=<n>` a lower one, `=0` off: the executor then sits out frames under
/// `LOW_MEMORY_MIB` available, the picture held, as before). It keeps `DS_NATIVE_WS_KEEP_MIB` (default 3072) of the PC's memory
/// available to the other programs: under that the cap comes down at once to this process's
/// working set less the shortfall and 256 MiB (never under the floor: 4 GiB, or the imports'
/// locked pages and 2 GiB more), Windows taking our least recently used pages out; with 2 GiB
/// more than that available it goes back up 256 MiB every 2 s, to the maximum. While it governs,
/// the executor no longer sits out frames for physical memory (only for the commit).
struct WsGov {
    max: u64,
    keep: u64,
    cap: u64,
    up_at: Instant,
    up_said: u64,
}

impl WsGov {
    fn new() -> Option<WsGov> {
        let max = match std::env::var("DS_NATIVE_WS_MAX_MIB").ok().and_then(|v| v.parse::<u64>().ok()) {
            Some(m) if m >= 1024 => m,
            Some(_) => return None,
            None => total_phys_mib()?,
        };
        let keep = std::env::var("DS_NATIVE_WS_KEEP_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(3072u64);
        if let Err(e) = set_ws_max(max) {
            crate::warn!("native exec: the working set's maximum of {max} MiB refused ({e})");
            return None;
        }
        crate::info!("native exec: the working set held to at most {max} MiB (a hard maximum: this process's least recently used pages go first), lower while under {keep} MiB of the PC's memory is available");
        WS_CAP[0].store(max, Ordering::Relaxed);
        WS_CAP[1].store(max, Ordering::Relaxed);
        Some(WsGov { max, keep, cap: max, up_at: Instant::now(), up_said: max })
    }

    fn tick(&mut self, phys: u64) {
        let floor = 4096u64.max((super::imports::LIVE_BYTES.load(Ordering::Relaxed) >> 20) + 2048).min(self.max);
        if phys < self.keep {
            let ws = process_mib().1;
            let want = ws.saturating_sub(self.keep - phys + 256).max(floor).min(self.cap);
            if want + 128 <= self.cap {
                match set_ws_max(want) {
                    Ok(()) => {
                        crate::info!("native exec: the working set's cap down to {want} MiB from {} ({phys} MiB of the PC's memory available, {ws} MiB resident)", self.cap);
                        self.cap = want;
                        self.up_said = want;
                        WS_CAP[0].store(want, Ordering::Relaxed);
                        WS_CAP[1].fetch_min(want, Ordering::Relaxed);
                        WS_CAP[2].fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => crate::warn!("native exec: the working set's cap of {want} MiB refused ({e})"),
                }
            }
            self.up_at = Instant::now();
        } else if phys > self.keep + 2048 && self.cap < self.max && self.up_at.elapsed() >= Duration::from_secs(2) {
            let want = (self.cap + 256).min(self.max);
            if set_ws_max(want).is_ok() {
                self.cap = want;
                WS_CAP[0].store(want, Ordering::Relaxed);
                WS_CAP[2].fetch_add(1, Ordering::Relaxed);
                if want == self.max || want >= self.up_said + 1024 {
                    self.up_said = want;
                    crate::info!("native exec: the working set's cap back up to {want} MiB ({phys} MiB of the PC's memory available)");
                }
            }
            self.up_at = Instant::now();
        }
    }
}

/// The memory line's note of the working set's cap.
fn ws_cap_note() -> String {
    match WS_CAP[0].load(Ordering::Relaxed) {
        0 => String::new(),
        c => format!("; held to at most {c} MiB (the lowest {} MiB, {} moves for the PC's memory)", WS_CAP[1].load(Ordering::Relaxed), WS_CAP[2].load(Ordering::Relaxed)),
    }
}

/// This process's page faults a second since the last call (soft and hard together), for the
/// memory line.
fn fault_rate() -> String {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    static LAST: parking_lot::Mutex<Option<(u32, Instant)>> = parking_lot::Mutex::new(None);
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return "?".into();
    }
    let now = Instant::now();
    let mut g = LAST.lock();
    let r = match *g {
        Some((n, t)) => format!("{:.0}", c.PageFaultCount.wrapping_sub(n) as f64 / now.duration_since(t).as_secs_f64().max(1e-3)),
        None => "?".into(),
    };
    *g = Some((c.PageFaultCount, now));
    r
}

/// This process's committed (private) and resident memory in MiB.
fn process_mib() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut PROCESS_MEMORY_COUNTERS_EX as *mut PROCESS_MEMORY_COUNTERS, c.cb) };
    if ok == 0 {
        (0, 0)
    } else {
        ((c.PrivateUsage >> 20) as u64, (c.WorkingSetSize >> 20) as u64)
    }
}

/// Every frame drawn, every 10 s and when it sits out: the machine's memory, this process's,
/// video memory, and the executor's own parts (images, mirror, snapshots held, queued uploads).
/// What the executor's thread is doing now, since when, and a count of its changes (`doing`):
/// the memory thread names it when it has stood 10 s (the executor stalled for a minute at
/// gameplay's drift checks and said nothing, runs -204954, -205643).
static EXEC_DOING: parking_lot::Mutex<(&'static str, Option<Tick>, u64)> = parking_lot::Mutex::new(("", None, 0));
/// The last dispatch pipeline the executor began making (the watchdog's line).
static CUR_PIPE_PROG: AtomicU64 = AtomicU64::new(0);

fn doing(what: &'static str) {
    let mut g = EXEC_DOING.lock();
    g.0 = what;
    g.1 = Some(Tick::now());
    g.2 += 1;
}

/// The executor's clock for its own per-op timing: the TSC, not `Instant` (a
/// QueryPerformanceCounter read cost ~100 ns here; the executor's ~8 reads an op were ~10% of its
/// thread in heavy views, run -224612).
#[derive(Clone, Copy, Debug)]
pub(super) struct Tick(u64);

impl Tick {
    #[inline]
    pub(super) fn now() -> Tick {
        Tick(unsafe { core::arch::x86_64::_rdtsc() })
    }

    #[inline]
    pub(super) fn elapsed(self) -> Duration {
        Tick::now() - self
    }
}

impl std::ops::Sub for Tick {
    type Output = Duration;
    #[inline]
    fn sub(self, earlier: Tick) -> Duration {
        static NS: OnceLock<f64> = OnceLock::new();
        let ns = *NS.get_or_init(|| 1e9 / crate::hle::kernel::time::tsc_hz().max(1) as f64);
        Duration::from_nanos((self.0.saturating_sub(earlier.0) as f64 * ns) as u64)
    }
}

/// The executor's device's memory budget probe (`Gpu::budget`), for any thread.
static NATIVE_BUDGET: OnceLock<::native::gpu::Budget> = OnceLock::new();

/// The process's use of the largest device-local heap and its budget (VK_EXT_memory_budget):
/// through the executor's device on its own, else main's.
fn device_budget() -> Option<(u64, u64)> {
    let b = if super::own() { NATIVE_BUDGET.get()?.device() } else { crate::gpu::vk::try_ctx()?.device_budget() };
    b.map(|(u, b)| (u, b.min(sim_vram_budget())))
}

/// `DS_NATIVE_VRAM_BUDGET_MIB=<n>` (tests of smaller cards on this one): the device's video memory
/// budget taken as at most n MiB, so the executor keeps its images and mirror as it would on a
/// card with that much (an 8 GB card's budget is ~7,300 MiB); the allocations themselves still
/// succeed past it here.
fn sim_vram_budget() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_VRAM_BUDGET_MIB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(u64::MAX, |m| m << 20))
}

fn memory_line(phys: u64, commit: u64) -> String {
    let win = crate::hostload::ours_vram().map_or("?".to_string(), |b| (b >> 20).to_string());
    if super::own() {
        return format!("{}; the process's dedicated video memory as Windows counts it {win} MiB", memory_line_own(phys, commit));
    }
    let main = crate::gpu::images::native_census().unwrap_or_else(|| "main's images busy".to_string());
    format!("{}; {main}; main's device allocations so far (frees not counted): {}; the process's dedicated video memory as Windows counts it {win} MiB", memory_line_own(phys, commit), crate::gpu::vk::alloc_census())
}

/// The process's use of the largest heap that is not device-local and its budget (VK_EXT_memory_budget).
pub(super) fn host_heap() -> String {
    let b = if super::own() { NATIVE_BUDGET.get().and_then(|b| b.host()) } else { crate::gpu::vk::try_ctx().and_then(|c| c.host_budget()) };
    b.map_or("unknown".to_string(), |(u, b)| format!("{} of budget {} MiB", u >> 20, b >> 20))
}

fn memory_line_own(phys: u64, commit: u64) -> String {
    let (private, resident) = process_mib();
    let vram = device_budget().map_or("unknown".to_string(), |(u, b)| format!("{} of budget {} MiB", u >> 20, b >> 20));
    // (The system-memory heap: the imports of guest memory and every host-visible allocation of
    // both devices count there; a lost device's report gives it too.)
    let vram = if super::own() {
        format!("{vram}, system memory's heap {}", host_heap())
    } else {
        format!("{vram} (and {} MiB the driver counts twice: main's video memory the executor imported), system memory's heap {}", crate::gpu::vk::IMPORTED_TWICE.load(Ordering::Relaxed) >> 20, host_heap())
    };
    let snaps: u64 = SNAPS.lock().values().map(|s| s.copied.values().map(|b| b.len() as u64).sum::<u64>()).sum();
    let (bl, bn, bm, bmn) = ::native::gpu::buffer_census();
    let ic = |i: usize| EXEC_IMG_CENSUS[i].load(Ordering::Relaxed);
    format!(
        "{phys} MiB of memory and {commit} MiB of commit available; this process {private} MiB committed, {resident} MiB resident ({} page faults a second{}); video memory (the process) {vram}; the executor's images {} MiB (and {} MiB over main's memory; its image blocks and slabs {} MiB (the slabs' {} MiB given out, {} MiB free; slabs made ahead {} ({} held now, {} freed unused), on its thread {}, freed empty {}), {} images in memory of their own, {} made with fewer levels than their T#s name (their extent's chain; {} uploads past it left out), its imports of main's memory {} ({} MiB)), its mirror's pages {} MiB (in {} MiB of blocks; the written-bit map's {}; by owner: {}; bound so far by the records' V#s {} MiB, their global pointers with an extent {} MiB, without one {} MiB; records whose V#s claimed short of their range {}), its buffers {} MiB in video memory ({}) and {} MiB mapped ({}; the largest, MiB: {}), snapshots held {} MiB, queued uploads {} MiB",
        fault_rate(),
        ws_cap_note(),
        EXEC_IMAGE_BYTES.load(Ordering::Relaxed) >> 20,
        EXEC_SHARED_BYTES.load(Ordering::Relaxed) >> 20,
        ic(0) >> 20,
        EXEC_SLABS[0].load(Ordering::Relaxed) >> 20,
        EXEC_SLAB_FREE.load(Ordering::Relaxed) >> 20,
        EXEC_SLABS[1].load(Ordering::Relaxed),
        EXEC_SLABS[6].load(Ordering::Relaxed),
        EXEC_SLABS[7].load(Ordering::Relaxed),
        EXEC_SLABS[2].load(Ordering::Relaxed),
        EXEC_SLABS[3].load(Ordering::Relaxed),
        ic(3),
        EXEC_SLABS[4].load(Ordering::Relaxed),
        EXEC_SLABS[5].load(Ordering::Relaxed),
        ic(1),
        ic(2) >> 20,
        EXEC_MIRROR_BYTES.load(Ordering::Relaxed) >> 20,
        EXEC_MIRROR_HELD.load(Ordering::Relaxed) >> 20,
        match EXEC_MARKS_BOUND.load(Ordering::Relaxed) {
            u64::MAX => "dense".to_string(),
            b => format!("{} MiB bound", b >> 20),
        },
        {
            let names = crate::engine::names();
            let mut v: Vec<(usize, u64)> = EXEC_MIRROR_OWNERS.iter().enumerate().map(|(k, b)| (k, b.load(Ordering::Relaxed))).filter(|x| x.1 >= 1 << 20).collect();
            v.sort_by_key(|x| std::cmp::Reverse(x.1));
            v.iter().take(8).map(|&(k, b)| format!("{} {} MiB", names.get(&(k as u8)).cloned().unwrap_or_else(|| if k == 0 { "none".to_string() } else { format!("owner {k}") }), b >> 20)).collect::<Vec<_>>().join(", ")
        },
        ::native::exec::MIRROR_GROWN[0].load(Ordering::Relaxed) >> 20,
        ::native::exec::MIRROR_GROWN[1].load(Ordering::Relaxed) >> 20,
        ::native::exec::MIRROR_GROWN[2].load(Ordering::Relaxed) >> 20,
        {
            let (n, (va, range, written)) = *::native::exec::BUFFER_CAPS.lock().unwrap_or_else(|e| e.into_inner());
            if n == [0, 0] {
                "none".to_string()
            } else {
                format!("{} read-only, {} written (the largest {va:#x}+{} MiB{})", n[0], n[1], range >> 20, if written { ", written" } else { "" })
            }
        },
        bl >> 20,
        bn,
        bm >> 20,
        bmn,
        ::native::gpu::buffer_largest(8),
        snaps >> 20,
        QUEUED_BYTES.load(Ordering::Relaxed) >> 20
    )
}

fn in_span(a: u64, n: u64) -> bool {
    a >= SPAN_BASE && a.saturating_add(n.max(1)) <= SPAN_END
}

/// A guest address whose dwords in the executor's memory are read after every
/// op that can write memory, from the title's flip `DS_NATIVE_EXEC_WATCH_FROM`
/// on (`DS_NATIVE_EXEC_WATCH=<hex address>`; `Run::watch`).
fn watch_at() -> Option<u64> {
    static W: OnceLock<Option<u64>> = OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_NATIVE_EXEC_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()))
}
static WATCH_FROM: OnceLock<u64> = OnceLock::new();

/// A pipeline key's part for its images' classes: two bits each, in handle order.
/// `DS_NATIVE_EXEC_JOIN_IMAGES=0`: a draw that writes a storage image does not join a batch of draws
/// that write memory (`Exec::draw_join`), as before 2026-11-30.
fn join_images() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_JOIN_IMAGES").ok().as_deref() != Some("0"))
}

/// A draw's colour and depth targets and their attachment views (`Run::last_tgt`).
type LastTargets = ([Option<super::draws::Surface>; 8], Option<(super::draws::Surface, bool)>, [Option<ash::vk::ImageView>; 8], Option<(ash::vk::ImageView, bool)>);

/// A graphics pipeline key's parts (`Run::draw`): the stages' image classes, the programs, the
/// baked state, the pixel stage's state, the vertex stage's wave size and its start instance SGPR.
type GfxKeyParts = (u64, u64, u64, Option<u64>, ::native::exec::GfxDesc, super::draws::PsState, bool, Option<u16>);

/// A graphics pipeline key's hash (`Run::draw`; the look-ahead's, `Run::gfx_key_of`).
fn gfx_key_hash(parts: &GfxKeyParts) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = KeyHasher::default();
    parts.0.hash(&mut h);
    parts.1.hash(&mut h);
    parts.2.hash(&mut h);
    parts.3.hash(&mut h);
    parts.4.hash(&mut h);
    parts.5.hash(&mut h);
    parts.6.hash(&mut h);
    parts.7.hash(&mut h);
    h.finish()
}

pub(super) fn class_key(classes: &[(usize, rdna::translate::NumClass)]) -> u64 {
    classes.iter().enumerate().fold(0u64, |a, (k, &(r, c))| {
        if r == LOD_OFF {
            return a ^ LOD_OFF_KEY;
        }
        if r == DYN_FORM {
            return a ^ DYN_FORM_KEY;
        }
        if r & FMT_TAG != 0 {
            return a ^ mix64(r as u64);
        }
        let b = match c {
            rdna::translate::NumClass::Float => 0u64,
            rdna::translate::NumClass::Uint => 1,
            rdna::translate::NumClass::Sint => 2,
        };
        a ^ (b << (2 * (k % 32))) ^ ((k as u64 >> 5) << 62)
    })
}

/// The image classes' entry of a command whose program measures the LOD statistics but whose
/// record binds no texture that enables their counting (`lod_entry`): its pipeline is made without
/// them (`apply_classes`). Not a resource: kept with the classes, it reaches the pipelines' keys,
/// the look-ahead's and the preparation's variants as they are (`prep`'s lines: `65535.u`).
const LOD_OFF: usize = 0xFFFF;
/// `class_key`'s part for `LOD_OFF` (apart from the positions' bits).
const LOD_OFF_KEY: u64 = 0x9E37_79B9_7F4A_7C15;

/// `DS_NATIVE_LOD_VARIANTS=0`: every command of a sampling program measures the LOD statistics,
/// as before 2026-12-02. (Measured on the GPU per sample, an implicit LOD query and two atomics a
/// subgroup on one bank, ahead of the guard that skips textures without counting: 93% of such
/// commands bind none, runs -065957 and -071236.)
fn lod_variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LOD_VARIANTS").ok().as_deref() != Some("0"))
}

/// The image classes' entries of a command's typed buffers' formats: `FMT_TAG`, the resource at
/// bit 20, its V#'s word 3's format and DST_SEL (19 bits) below. Its pipeline is made with that
/// format (`apply_classes`) instead of the shader decoding the V#'s at every access through a
/// table it fills (`FORMAT_RT`), as main's runtime does with the one format it sees a program's
/// buffer bound with (`shaders::single_format`). (The froxel fog cb83739fea041817, nine formatted
/// loads in its loops, took ~2.0 ms a flip standing at Sec01's start against main's 0.27 ms for
/// the same 23,085 groups, runs -071236 and -070333.)
const FMT_TAG: usize = 1 << 40;

/// `DS_NATIVE_FMT_VARIANTS=0`: typed buffers decoded in the shader (`FORMAT_RT`), as before
/// 2026-12-02.
fn fmt_variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_FMT_VARIANTS").ok().as_deref() != Some("0"))
}

/// A 64-bit mix (splitmix64's finalizer): `class_key`'s part for an entry that is not a
/// position's class.
/// The compute shader objects the title made (`sceAgcCreateShader`), by their code's address: each
/// object's group size and RSRC2 with the title's flip it was made at, eight at most an address
/// (the look-ahead's note of a program dispatched in a new shape: made with that shape or not).
static CS_OBJECTS: parking_lot::Mutex<Option<HashMap<u64, Vec<([u32; 3], u32, u64)>>>> = parking_lot::Mutex::new(None);

/// Compute shader objects the title made in a shape new for their code (`note_cs_object`): the
/// executor begins its program's pipelines in that shape at once (`Run::start_new_shapes`). The
/// title makes them 5-8 flips before their first dispatch, whose pipeline built only once that
/// dispatch was listed held the executor 333 and 437 ms (runs -061227, -061924).
static CS_NEW: parking_lot::Mutex<Vec<(u64, [u32; 3], u32, u64)>> = parking_lot::Mutex::new(Vec::new());
static CS_NEW_ANY: AtomicBool = AtomicBool::new(false);

pub(crate) fn note_cs_object(addr: u64, local: [u32; 3], rsrc2: u32) {
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed);
    let mut g = CS_OBJECTS.lock();
    let v = g.get_or_insert_with(HashMap::new).entry(addr).or_default();
    if v.len() < 8 && !v.iter().any(|&(l, r, _)| l == local && r == rsrc2) {
        v.push((local, rsrc2, flip));
        let mut q = CS_NEW.lock();
        if q.len() < 4096 {
            q.push((addr, local, rsrc2, flip));
            CS_NEW_ANY.store(true, Ordering::Release);
        }
    }
}

/// A dispatch's shape for the look-ahead (`Prebuild::seen_shapes`): its program with its wave
/// size, group size and RSRC2, the parts of its pipeline's key read without its records.
fn cs_shape(pid: u64, wave64: bool, local: [u32; 3], rsrc2: u32) -> u64 {
    let s = (local[0] as u64) | (local[1] as u64) << 11 | (local[2] as u64) << 22 | (wave64 as u64) << 33;
    mix64(pid ^ mix64(s ^ (rsrc2 as u64).rotate_left(34)))
}

fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// `classes` with the command's variant's entries (program `prog`, record `rec` by writer `w`,
/// typed buffers' words `fmts`, the counted textures `lod` as the walk counted them, else counted
/// here): `LOD_OFF` when it needs no LOD statistics, and its typed buffers' formats (`FMT_TAG`)
/// where its program decodes them at run time.
fn variant_entries(prog: &Prog, w: &Writer, rec: &[u32], fmts: &[(u32, u32)], lod: Option<u64>, classes: &mut Vec<(usize, rdna::translate::NumClass)>) {
    if prog.spec.lod_stats && lod_variants_on() && lod.unwrap_or_else(|| w.lod_counted(rec)) == 0 {
        classes.push((LOD_OFF, rdna::translate::NumClass::Uint));
    }
    if fmt_variants_on() {
        for &(r, w3) in fmts {
            // (Format 0, FORMAT_INVALID, reads zero: left to the run-time decode, which does so.)
            let rt = if r < 64 { prog.fmt_rt >> r & 1 != 0 } else { matches!(prog.spec.resources.get(r as usize), Some(rdna::translate::ResSpec::Buffer { format, .. }) if *format == rdna::translate::FORMAT_RT) };
            if rt && (w3 >> 12) & 0x7F != 0 && r < 1 << 20 {
                classes.push((FMT_TAG | (r as usize) << 20 | (w3 & 0x7FFFF) as usize, rdna::translate::NumClass::Uint));
            }
        }
    }
}

/// A spec's image resources given the classes their views have (and without the LOD statistics
/// where `LOD_OFF` is among them, its typed buffers' formats where `FMT_TAG` entries give them).
fn apply_classes(spec: &mut rdna::translate::Spec, classes: &[(usize, rdna::translate::NumClass)]) {
    for &(r, c) in classes {
        if r == LOD_OFF {
            spec.lod_stats = false;
            continue;
        }
        if r == DYN_FORM {
            spec.dyn_classes = true;
            continue;
        }
        if r & FMT_TAG != 0 {
            let (res, w3) = ((r >> 20) & 0xFFFFF, (r & 0x7FFFF) as u32);
            if let Some(rdna::translate::ResSpec::Buffer { format, dst_sel }) = spec.resources.get_mut(res) {
                *format = ((w3 >> 12) & 0x7F) as u8;
                *dst_sel = (w3 & 0xFFF) as u16;
            }
            continue;
        }
        if let Some(rdna::translate::ResSpec::Image { class, .. }) = spec.resources.get_mut(r) {
            *class = c;
        }
    }
}

/// `DS_NATIVE_EXEC_SKIP=<hash>+<hash>`: programs prepared but not dispatched
/// (`Run::dispatch`; diagnosis).
fn skipped_prog(h: u64) -> bool {
    static S: OnceLock<Vec<u64>> = OnceLock::new();
    S.get_or_init(|| std::env::var("DS_NATIVE_EXEC_SKIP").unwrap_or_default().split(['+', ',']).filter_map(|x| u64::from_str_radix(x.trim(), 16).ok()).collect()).contains(&h)
}

/// `DS_NATIVE_EXEC_PROBE=<hash>:<pc>:<register>[:s]` (hex hash and pc): the
/// probe given to that program's translation (`Run::dispatch`).
fn probe_spec() -> Option<(u64, u32, u32)> {
    static P: OnceLock<Option<(u64, u32, u32)>> = OnceLock::new();
    *P.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_EXEC_PROBE").ok()?;
        let f: Vec<&str> = v.split(':').collect();
        let h = u64::from_str_radix(f.first()?.trim(), 16).ok()?;
        let pc = u32::from_str_radix(f.get(1)?.trim().trim_start_matches("0x"), 16).ok()?;
        let reg: u32 = f.get(2)?.trim().parse().ok()?;
        let sgpr = f.get(3).is_some_and(|x| x.trim() == "s");
        Some((h, pc, if sgpr { reg | rdna::translate::PROBE_SGPR } else { reg }))
    })
}

fn readable(a: u64, n: u64) -> bool {
    crate::gpu::cp::guest_readable(a, n)
}

/// A 64-bit hash of a guest page's contents (a change detector).
fn page_hash(a: u64) -> u64 {
    bytes_hash(unsafe { std::slice::from_raw_parts(a as *const u8, PAGE as usize) })
}

/// Every frame drawn: a sample of a read range's bytes (64 bytes at up to 64
/// places spread over it, unreadable places counted as such). While it stays
/// the same, the range's static pages are kept as they were; a change walks
/// them again (`Front::take`).
fn sample_hash(base: u64, size: u64) -> u64 {
    let n = (size / 64).clamp(1, 64);
    let step = (size / n) & !63;
    let mut h = 0x243F_6A88_85A3_08D3u64 ^ size;
    for i in 0..n {
        let a = ((base + i * step) & !63).min((base + size).saturating_sub(64) & !63).max(base & !63);
        let v = if readable(a, 64) { bytes_hash(unsafe { std::slice::from_raw_parts(a as *const u8, 64) }) } else { 0x5A5A };
        h = (h ^ v).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23);
    }
    h
}

/// `page_hash` of each page (page numbers), on up to `HASH_THREADS` threads when there are at
/// least `HASH_PAR_MIN` of them (the same hashes either way).
fn hash_pages(pages: &[u64]) -> Vec<u64> {
    const HASH_PAR_MIN: usize = 2048;
    static THREADS: OnceLock<usize> = OnceLock::new();
    let n = *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, |c| (c.get() / 2).clamp(1, 6)));
    if pages.len() < HASH_PAR_MIN || n < 2 {
        return pages.iter().map(|&p| page_hash(p << 12)).collect();
    }
    let chunk = pages.len().div_ceil(n);
    let mut out = vec![0u64; pages.len()];
    std::thread::scope(|sc| {
        for (src, dst) in pages.chunks(chunk).zip(out.chunks_mut(chunk)) {
            sc.spawn(move || {
                for (d, &p) in dst.iter_mut().zip(src) {
                    *d = page_hash(p << 12);
                }
            });
        }
    });
    out
}

/// The hash `page_hash` gives a page of these bytes (never 0: that marks an
/// unreadable page).
fn bytes_hash(b: &[u8]) -> u64 {
    // (Four independent chains: the multiplies' latency bounded two chains at ~8 GB/s, and the
    // walk hashed ~700 MB a gameplay flip, ~86 ms of its ~400, run -053024. A whole page is a
    // multiple of 32 bytes; a tail is folded in by the two-chain loop.)
    let w: &[u64] = unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u64, b.len() / 8) };
    let (mut x, mut y) = (0x9E37_79B9_7F4A_7C15u64, 0xC2B2_AE3D_27D4_EB4Fu64);
    let (mut u, mut v) = (0x1656_67B1_9E37_79F9u64, 0x27D4_EB2F_1656_67C5u64);
    let quads = w.chunks_exact(4);
    let rest = quads.remainder();
    for c in quads {
        x = (x ^ c[0]).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
        y = (y ^ c[1]).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
        u = (u ^ c[2]).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(27);
        v = (v ^ c[3]).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(33);
    }
    for c in rest.chunks_exact(2) {
        x = (x ^ c[0]).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
        y = (y ^ c[1]).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
    }
    (x ^ y.rotate_left(17) ^ u.rotate_left(41) ^ v.rotate_left(53)).max(1)
}

fn compare(func: u32, v: u64, r: u64) -> bool {
    match func & 7 {
        0 => true,
        1 => v < r,
        2 => v <= r,
        3 => v == r,
        4 => v != r,
        5 => v >= r,
        6 => v > r,
        _ => false,
    }
}

fn guest_value(a: u64, wide: bool) -> Option<u64> {
    if !readable(a, if wide { 8 } else { 4 }) {
        return None;
    }
    Some(unsafe { if wide { std::ptr::read_volatile(a as *const u64) } else { std::ptr::read_volatile(a as *const u32) as u64 } })
}

/// Pages as merged intervals [start, end) (the taint of left-out work's
/// writable ranges: thousands of draws a frame name large ranges).
#[derive(Default, Clone)]
struct Pages(BTreeMap<u64, u64>);

impl Pages {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The number of pages in the set.
    fn len(&self) -> u64 {
        self.0.iter().map(|(a, b)| b - a).sum()
    }

    /// Adds pages [a, b).
    fn add(&mut self, mut a: u64, mut b: u64) {
        if a >= b {
            return;
        }
        // Merge with the interval that starts at or before `a` and reaches it, then every one
        // starting inside [a, b].
        if let Some((&s, &e)) = self.0.range(..=a).next_back() {
            if e >= a {
                if e >= b {
                    return;
                }
                a = s;
                self.0.remove(&s);
            }
        }
        let inside: Vec<(u64, u64)> = self.0.range(a..=b).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in inside {
            b = b.max(e);
            self.0.remove(&s);
        }
        self.0.insert(a, b);
    }

    /// Removes pages [a, b).
    fn remove(&mut self, a: u64, b: u64) {
        if a >= b {
            return;
        }
        if let Some((&s, &e)) = self.0.range(..a).next_back() {
            if e > a {
                self.0.insert(s, a);
                if e > b {
                    self.0.insert(b, e);
                }
            }
        }
        let inside: Vec<(u64, u64)> = self.0.range(a..b).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in inside {
            self.0.remove(&s);
            if e > b {
                self.0.insert(b, e);
            }
        }
    }

    /// The pages from the set's first to the end of its last interval (None when it is empty).
    fn span(&self) -> Option<(u64, u64)> {
        Some((*self.0.first_key_value()?.0, *self.0.last_key_value()?.1))
    }

    /// Whether any page of [a, b) is in the set: the last interval starting before `b` reaches past
    /// `a` (the intervals are disjoint and merged where they touch, so no earlier one can), one
    /// lookup instead of two.
    fn overlaps(&self, a: u64, b: u64) -> bool {
        self.0.range(..b.max(a + 1)).next_back().is_some_and(|(_, &e)| e > a)
    }

    fn contains(&self, p: u64) -> bool {
        self.overlaps(p, p + 1)
    }

    /// Whether every page of [a, b) is in the set (its intervals are merged where they touch: one
    /// holds them all), with no list made (`gaps(a, b).is_empty()` made one).
    fn covers(&self, a: u64, b: u64) -> bool {
        a >= b || self.0.range(..=a).next_back().is_some_and(|(_, &e)| e >= b)
    }

    /// The parts of [a, b) not in the set, in order.
    fn gaps(&self, a: u64, b: u64) -> Vec<(u64, u64)> {
        let mut v = Vec::new();
        let mut x = a;
        if let Some((_, &e)) = self.0.range(..=a).next_back() {
            x = x.max(e);
        }
        for (&s, &e) in self.0.range(a..b) {
            if s > x {
                v.push((x, s));
            }
            x = x.max(e);
            if x >= b {
                break;
            }
        }
        if x < b {
            v.push((x, b));
        }
        v
    }

    fn intervals(&self) -> Vec<(u64, u64)> {
        self.0.iter().map(|(&s, &e)| (s, e)).collect()
    }

    /// The parts of [a, b) in the set, in order: each interval that overlaps it, clipped to it.
    fn within(&self, a: u64, b: u64) -> impl Iterator<Item = (u64, u64)> + '_ {
        let first = self.0.range(..a).next_back().filter(|&(_, &e)| e > a).map(|(_, &e)| (a, e.min(b)));
        first.into_iter().chain(self.0.range(a..b).map(move |(&s, &e)| (s, e.min(b))))
    }

    fn count(&self) -> u64 {
        self.0.iter().map(|(&s, &e)| e - s).sum()
    }
}

/// A stage's record as the walk's ops carry it (`shadow::PreRec`: the pre-walk's, shared with the
/// records it keeps by identity and the ops naming the same one, or the walk's own), its words
/// copied only where the executor changes them (`words_mut`). Its user words, program address and
/// sources (buffer ranges, load words' and T#s' addresses, typed buffers' formats, counted
/// textures) are the record's.
pub(super) struct RecRef {
    pub(super) pre: std::sync::Arc<super::shadow::PreRec>,
    own: Option<Vec<u32>>,
}

impl RecRef {
    pub(super) fn new(pre: std::sync::Arc<super::shadow::PreRec>) -> RecRef {
        RecRef { pre, own: None }
    }

    fn words(&self) -> &[u32] {
        self.own.as_deref().unwrap_or(&self.pre.rec)
    }

    /// The words to change: the pre-walk's copied the first time.
    fn words_mut(&mut self) -> &mut Vec<u32> {
        let pre = &self.pre;
        self.own.get_or_insert_with(|| pre.rec.clone())
    }

    fn user(&self) -> &[u32] {
        &self.pre.user
    }

    fn code(&self) -> u64 {
        self.pre.addr
    }

    fn srcs(&self) -> &::native::record::Sources {
        &self.pre.srcs
    }

    /// The words to place and record: the changed copy, the record's own where nothing else holds
    /// it, else copied into `buf` (a buffer the executor keeps, `Run::rec_bufs`). With a grave
    /// (`Run::grave`): the changed copy, else the words copied into `buf`, and the shared record
    /// left to the grave, so the executor's thread frees none of the walk's allocations. (Their
    /// drops here, blocks of other threads', made `into_vec_in` and `place` ~15% of the
    /// executor's busy time at the level load, mimalloc's frees 8.8%, run -144437; with the grave
    /// ~8% and 1.4%, run -154850.)
    fn into_vec_in(self, mut buf: Vec<u32>, grave: Option<&mut Vec<std::sync::Arc<super::shadow::PreRec>>>) -> Vec<u32> {
        if let Some(g) = grave {
            let v = match self.own {
                Some(v) => v,
                None => {
                    buf.clear();
                    buf.extend_from_slice(&self.pre.rec);
                    buf
                }
            };
            g.push(self.pre);
            return v;
        }
        match self.own {
            Some(v) => v,
            None => match std::sync::Arc::try_unwrap(self.pre) {
                Ok(p) => p.rec,
                Err(p) => {
                    buf.clear();
                    buf.extend_from_slice(&p.rec);
                    buf
                }
            },
        }
    }
}

/// The item runs' counts on the walk's and the executor's side (`shadow::item_runs`): the walk's
/// members, the executor's over their run's first, those checked the same as the full path's and
/// unlike it, and members the executor ran as any dispatch.
static ITEM_RUNS_X: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// A dispatch's groups when USE_THREAD_DIMENSIONS (the initiator's bit 5) gives its sizes in
/// threads: rounded up to whole groups of `local`, as main's renderer does. Before 2026-12-05
/// native ran them as groups, `local` times too many (the title's buffer fills 64 times: their
/// stores past the buffer's records dropped, the GPU's time not; NATIVE-FINDINGS.md 2026-12-05).
/// A size that is not whole groups runs its last group's lanes past it, as in main's renderer, and
/// is logged; an indirect one's arguments are read as groups (not converted yet), logged too.
fn thread_groups(hash: u64, groups: Groups, local: [u32; 3], initiator: u32) -> Groups {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<(u64, [u32; 3], u8)>>> = parking_lot::Mutex::new(None);
    let (out, kind, threads) = match groups {
        Groups::Direct(t) => {
            let partial = (0..3).any(|k| t[k] % local[k].max(1) != 0);
            (Groups::Direct([0, 1, 2].map(|k| t[k].div_ceil(local[k].max(1)))), partial as u8, t)
        }
        Groups::Indirect(_) => (groups, 2, [0; 3]),
    };
    let n = N[kind as usize].fetch_add(1, Relaxed) + 1;
    let first = {
        let mut g = SEEN.lock();
        let m = g.get_or_insert_with(std::collections::HashSet::new);
        m.len() < 32 && m.insert((hash, if kind == 1 { threads } else { [0; 3] }, kind))
    };
    if first {
        match (kind, out) {
            (2, _) => crate::warn!("native exec: program {hash:016x}'s indirect dispatch with its sizes in threads (initiator {initiator:#x}): its arguments read as groups, not converted ({n} so far)"),
            (_, Groups::Direct(g)) => crate::info!("native exec: program {hash:016x} dispatched with its sizes in threads {threads:?}, run as {g:?} groups of {local:?} (initiator {initiator:#x}){}; {n} so far", if kind == 1 { ", its last group partial: the lanes past it run" } else { "" }),
            _ => {}
        }
    }
    out
}

/// What the item runs' members cost against whole dispatches, by stage (nanoseconds and counts):
/// the records' thread's member and whole dispatch records, the walk's members and whole
/// dispatches, the executor's (an op from its start, its snapshot's part with it).
static MEMBER_COST: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static MEMBER_COST_PREV: parking_lot::Mutex<[u64; 12]> = parking_lot::Mutex::new([0; 12]);

/// One of `MEMBER_COST`'s six: 0 the records' members, 1 their whole dispatches, 2 the walk's
/// members, 3 its whole dispatches, 4 the executor's members, 5 its whole dispatches.
pub(super) fn member_cost(k: usize, t: Tick) {
    MEMBER_COST[2 * k].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    MEMBER_COST[2 * k + 1].fetch_add(1, Ordering::Relaxed);
}
/// The records' thread's counts and these at the last report.
static ITEM_RUNS_PREV: parking_lot::Mutex<[u64; 15]> = parking_lot::Mutex::new([0; 15]);
/// The walk's members with a written buffer of their own (`shadow::item_runs_written`).
static ITEM_RUNS_WRITTEN: AtomicU64 = AtomicU64::new(0);
static ITEM_RUNS_WRITTEN_PREV: AtomicU64 = AtomicU64::new(0);

/// The item runs' report (`shadow::item_runs`): a flip's counts in the last `fl` flips.
fn item_runs_report(fl: f64) {
    let r = &super::shadow::ITEM_RUN_REC;
    let now: [u64; 15] = std::array::from_fn(|i| if i < 10 { r[i].load(Ordering::Relaxed) } else { ITEM_RUNS_X[i - 10].load(Ordering::Relaxed) });
    let mut prev = ITEM_RUNS_PREV.lock();
    let d: [f64; 15] = std::array::from_fn(|i| now[i].saturating_sub(prev[i]) as f64 / fl.max(1.0));
    *prev = now;
    if super::shadow::item_runs_census() {
        if let Some(m) = super::shadow::ITEM_RUNS_BY_PROG.lock().take() {
            let mut v: Vec<(u64, [u64; 7])> = m.into_iter().collect();
            v.sort_by_key(|e| std::cmp::Reverse(e.1[..6].iter().sum::<u64>()));
            let top: Vec<String> = v.iter().take(12).map(|(h, c)| format!("{h:016x} {:.0} members, no member {:.0} (written {:.0}, image {:.0}, format {:.0}, other {:.0})", c[6] as f64 / fl, c[..6].iter().sum::<u64>() as f64 / fl, c[2] as f64 / fl, c[3] as f64 / fl, c[4] as f64 / fl, (c[0] + c[1] + c[5]) as f64 / fl)).collect();
            crate::info!("native exec: item runs by program, a flip in the last {fl:.0} flips, the most refused: {}", top.join("; "));
        }
    }
    if super::shadow::item_runs_written() {
        let n = ITEM_RUNS_WRITTEN.load(Ordering::Relaxed);
        let k = n.saturating_sub(ITEM_RUNS_WRITTEN_PREV.swap(n, Ordering::Relaxed)) as f64 / fl.max(1.0);
        crate::info!("native exec: item runs: the walk's members with a written buffer of their own {k:.1} a flip");
    }
    {
        let now: [u64; 12] = std::array::from_fn(|i| MEMBER_COST[i].load(Ordering::Relaxed));
        let mut pv = MEMBER_COST_PREV.lock();
        let d: [u64; 12] = std::array::from_fn(|i| now[i].saturating_sub(pv[i]));
        *pv = now;
        let us = |k: usize| d[2 * k] as f64 / 1e3 / (d[2 * k + 1].max(1)) as f64;
        let ms = |k: usize| d[2 * k] as f64 / 1e6 / fl.max(1.0);
        let n = |k: usize| d[2 * k + 1] as f64 / fl.max(1.0);
        crate::info!("native exec: item runs' cost, a flip in the last {fl:.0} flips: the records' thread {:.2} us a member ({:.0}, {:.2} ms) and {:.2} us a whole dispatch ({:.0}, {:.2} ms); the walk {:.2} us a member ({:.0}, {:.2} ms) and {:.2} a whole dispatch ({:.0}, {:.2} ms); the executor {:.2} us a member ({:.0}, {:.2} ms) and {:.2} a whole dispatch ({:.0}, {:.2} ms), each from its op's start (its snapshot's part with it)", us(0), n(0), ms(0), us(1), n(1), ms(1), us(2), n(2), ms(2), us(3), n(3), ms(3), us(4), n(4), ms(4), us(5), n(5), ms(5));
    }
    crate::info!("native exec: item runs, a flip in the last {fl:.0} flips: the records' thread {:.0} members, {:.0} runs begun; no member for the shape {:.1}, a failed read {:.1}, a written resource {:.1}, an image {:.1}, a format {:.1}, a buffer outside {:.1}; checked {:.0} as the whole writer's, {:.1} unlike it; the walk's members {:.0}; the executor's {:.0} over their run's first (checked {:.0} as the full path's, {:.1} unlike it), {:.1} run as any dispatch", d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14]);
}

/// Records gathered before they go to the grave's thread (`Run::grave_flush`; at every flip too).
const GRAVE_BATCH: usize = 512;

/// `DS_NATIVE_GRAVE=0`: the records the executor is done with dropped on its thread
/// (`RecRef::into_vec_in`), as before 2026-12-03.
fn grave_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GRAVE").ok().as_deref() != Some("0"))
}

/// An item run's first dispatch as the executor ran it (`Run::dispatch_member`, `shadow::item_runs`):
/// its run, its pipeline's key and the streak's, the op it or its run's last member ran as
/// (`Run::op_n`) and their queue, its written ranges, and its words as placed (taken from the
/// executor's last record when its first member comes).
struct MemberTpl {
    run: u64,
    key: PipeKey,
    pkey: (u64, bool, [u32; 3], u32, u64),
    op_n: u64,
    queue: u32,
    wb: Vec<(u64, u64)>,
    placed: Option<Vec<u32>>,
}

/// A dispatch as the executor runs it.
struct Disp {
    prog: &'static Prog,
    w: &'static Writer<'static>,
    wave64: bool,
    local: [u32; 3],
    rsrc2: u32,
    /// Its record, user words, program address and sources (`RecRef`).
    rec: RecRef,
    groups: Groups,
    /// The COND_EXEC word it runs under (`Front::cond`).
    cond: Option<u64>,
    /// Its record's load words from pages the executor owns (`Exec::rec_loads`).
    own_loads: Vec<(u32, u64, u32)>,
    /// The snapshot governing it, and whether its record's load words were patched already.
    snap: Option<usize>,
    loads_done: bool,
    /// A traced program's written ranges (`DS_NATIVE_EXEC_TRACE`), for the
    /// executor's order report.
    note: Option<Vec<(u64, u64)>>,
    /// Alone mode: its small written ranges, written back to guest memory at the next label or
    /// submission end (`Run::guest`).
    wb: Vec<(u64, u64)>,
    /// The look clock at its submission's hand-over (`Run::loads_changed`).
    h: u64,
    /// (`gpu_loads_check`: its loads read on the GPU, with its program.)
    gpu: Vec<(u64, u32, u64)>,
}

/// A draw as the executor runs it: its stages' programs, writers and
/// records (guest addresses), and its plan.
struct DrawOp {
    /// Its stages' programs, writers and records (`RecRef`: their user words, program addresses
    /// and sources with them).
    vs: (&'static Prog, &'static Writer<'static>, RecRef),
    ps: Option<(&'static Prog, &'static Writer<'static>, RecRef)>,
    plan: super::draws::Plan,
    cond: Option<u64>,
    vs_own_loads: Vec<(u32, u64, u32)>,
    ps_own_loads: Vec<(u32, u64, u32)>,
    /// The snapshot governing it, and whether its records' load words were patched already.
    snap: Option<usize>,
    loads_done: bool,
    /// The look clock at its submission's hand-over (`Run::loads_changed`).
    h: u64,
    /// (`DS_NATIVE_EXEC_TRACE_DEPTH`: the draw's number and its input ranges,
    /// read from the mirror right before it runs, to the run folder.)
    xdump: Option<(u64, Vec<(String, u64, u64)>)>,
    /// An indirect draw's: the programs (0 the CP) that wrote its records'
    /// page in the frame before it, in walk order, and how the memory rule
    /// found that page at the walk (the draw guard's line).
    args_writers: Vec<u64>,
    args_note: String,
    /// The memory rule's log length at its walk, and (filled at the held
    /// frame's flip) the programs that wrote its records' page after it in
    /// the frame, in walk order: work another queue runs before it.
    args_log_at: usize,
    args_after: Vec<u64>,
    /// Alone mode: the buffer ranges its programs store to that are written back (`alone_wb`).
    wb: Vec<(u64, u64)>,
    /// `Exec::draw_join`: whether it may share a rendering instance with draws before it that write
    /// memory, and the spans of the memory it reads and writes.
    join: (bool, Option<(u64, u64)>, Option<(u64, u64)>),
    /// (`gpu_loads_check`: its stages' loads read on the GPU, with their programs.)
    gpu: Vec<(u64, u32, u64)>,
}

/// A write that reached a surface's fast-clear metadata: the surface, its
/// metadata and clear values, the value the write stored when known (a
/// fill's), the layers reached (0: the whole image).
struct FastClearOp {
    key: crate::gpu::images::ImageKey,
    meta: u64,
    clear: [u32; 2],
    known: Option<u32>,
    layers: u128,
    /// What wrote the metadata (a program's hash; 1: a DMA copy): the decisions the executor
    /// predicts are kept by it.
    writer: u64,
}

/// Every frame drawn: what the GPU writes into an image's memory (a fill's zeros, a fast clear's
/// code) predicted from the frame before instead of read back from the mirror, which waits for
/// all the executor's work (8.4 ms a flip of image fills and 5 ms of fast clears at the main
/// menu, its thread 100% busy at ~30 flips a second); each prediction is checked by a probe read
/// later (`DS_NATIVE_EXEC_PREDICT=0`: read back every time).
fn predict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| continuous() && std::env::var("DS_NATIVE_EXEC_PREDICT").ok().as_deref() != Some("0"))
}

/// A prediction checked by probes (`Run::poll_probes`).
enum ProbeWhat {
    /// An image fill: the image and writer, whether its memory was predicted zero.
    Fill((crate::gpu::images::ImageKey, u64), bool),
    /// A fast clear: the metadata address and writer, the uniform word predicted.
    Clear((u64, u64), Option<u32>),
    /// `gpu_loads_check`: a load read on the GPU: its program, address, guest memory's words at
    /// the command, the flip, and its pages' state then (`Run::gpu_loads_capture`).
    GpuLoad(u64, u64, Vec<u32>, u64, u8),
}

struct ProbeCheck {
    what: ProbeWhat,
    /// The probes' slots and lengths, and the timeline value once all are there.
    slots: Vec<(usize, usize)>,
    after: u64,
}

/// A 64-bit FNV-1a hash of dwords (diagnosis).
fn fnv(v: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in v {
        h ^= *w as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// The layers of a layered surface (metadata at `meta`, `per` bytes a layer)
/// whose metadata starts inside [b, e) (`fill`: with its first dword inside),
/// a bit a layer (main's `layers_reached`).
fn layers_reached(meta: u64, per: u64, layers: u32, b: u64, e: u64, fill: bool) -> u128 {
    let mut mask = 0u128;
    for j in 0..layers.min(128) {
        let at = meta + j as u64 * per;
        if at >= b && at < e && (!fill || at + 4 <= e) {
            mask |= 1u128 << j;
        }
    }
    mask
}

/// A draw stage the walk recorded (for the draw it belongs to).
struct Stage {
    kind: u8,
    prog: &'static Prog,
    w: &'static Writer<'static>,
    /// Its record, user words, program address and sources (`shadow::PreRec`).
    pre: std::sync::Arc<super::shadow::PreRec>,
    ok: bool,
    /// Why it is not recorded whole (when it is not).
    why: String,
}

impl Stage {
    fn sources(&self) -> &::native::record::Sources {
        &self.pre.srcs
    }
}

enum Op {
    /// Guest bytes copied at the submission, for the mirror.
    Upload(Vec<(u64, Vec<u8>)>),
    Dispatch(Box<Disp>),
    /// A CP write (labels: the executor's promises); `wd` WRITE_DATA's (not RELEASE_MEM's).
    Write { addr: u64, data: Vec<u32>, wd: bool },
    /// `epoch`: the flips the walk had met when it met the wait; `walk`: the
    /// label's value in guest memory then.
    /// `exec_takes`: the map window's pages (page numbers [p0, p1)) the next command reads or
    /// writes: those the CPU wrote since the last take, and those never copied, copied first.
    Take(Vec<(u64, u64)>, u64),
    /// (`sub`: main's queue and its index of the wait's submission, the walk's `sub_index`.)
    Wait { addr: u64, wide: bool, func: u32, reference: u64, mask: u64, epoch: u64, walk: Option<u64>, sub: Option<(u32, u64)> },
    Fill { addr: u64, bytes: u64, value: u32 },
    /// A fast clear (`Front::fast_clears`).
    FastClear(Box<FastClearOp>),
    /// A write or fill over [base, base + len) that may cover images'
    /// memory, the value it stores when known (`Front::image_fills`).
    /// `color`: the element a fill kernel stores at every index (`FILL_KERNEL`, `fill_element`).
    ImageFill { base: u64, len: u64, value: Option<u32>, writer: u64, color: Option<FillElement> },
    /// The work after it in its submission reads what snapshot `k` holds
    /// (`Snap`): made an Upload of it at the release.
    SnapMark(usize),
    /// Every frame drawn: the mirror's pages (64 KiB from the span's base) the walk confirmed it
    /// no longer counts on (`Front::begin`): unbound here, in the walk's order, so that work
    /// walked before still finds them and work after uploads them again.
    MirrorRelease(Vec<u64>),
    /// Alone mode (`alone`): what the command processor's effect makes in guest memory and for
    /// the title once the work before it is done.
    Guest(Box<GuestOp>),
    Copy { src: u64, dst: u64, bytes: u64 },
    /// The title's flip, with the flipped display buffer's address.
    /// The flipped display buffer, and the flip's tag (`compare`).
    Flip(Option<u64>, u64),
    /// Heap indices the title side's registry gave (`native_rt::images`).
    Views(Vec<(u32, [u32; 8], View)>, Vec<(u32, [u32; 4], bool)>),
    /// The title's ordering point (a partial flush or cache event,
    /// ACQUIRE_MEM): what came before completes first.
    Barrier,
    /// A draw (stage 3's first slice, `native_rt::draws`).
    Draw(Box<DrawOp>),
    /// The submission's end: its command buffer is submitted.
    End,
}

struct Sub {
    queue: u32,
    ops: Vec<Op>,
    upload_bytes: u64,
}

struct CheckReq {
    /// Compare the frame since the last sync (else sync only).
    compare: bool,
    /// Pages written since the last sync (intervals) and the writes in walk
    /// order (first page, end page, writer).
    written: Vec<(u64, u64)>,
    log: Vec<(u64, u64, u64)>,
    inputs: HashMap<u64, (Vec<(u64, u64)>, u64)>,
    /// The hash each page had when the last sync wrote it.
    synced: HashMap<u64, u64>,
    /// Every own page (intervals): synced from guest memory.
    sync: Vec<(u64, u64)>,
    /// Pages left-out work writes, or work that read such pages wrote
    /// (since the last sync).
    tainted: Pages,
    /// Image bases left-out work wrote (render targets, storage images), or
    /// work that read such images did.
    tainted_bases: HashSet<u64>,
    deadline: Instant,
    reply: SyncSender<CheckRep>,
}

struct CheckRep {
    text: String,
    /// The executor's state was synced (the next frame starts equal).
    synced: bool,
    /// Pages whose uploads it dropped (not run at the hold): the title
    /// side's hashes of them no longer describe the mirror.
    dropped_pages: Vec<u64>,
    /// Per page synced from guest memory: the hash of the bytes the
    /// executor copied into the mirror (the title's threads write on while
    /// it is held, so a hash taken after the reply can name bytes it never
    /// got).
    sync_hashes: HashMap<u64, u64>,
}

enum Msg {
    Sub(Sub),
    /// The held frame's submissions, taken whole before any of it runs: a
    /// wait in one on a label a later one writes is then known as the GPU's
    /// (taken one by one, the first ran before the rest arrived and such a
    /// wait passed on guest memory, main's later value: a compute program
    /// wrote a view's constants for the next pass before the shadow
    /// casters of the first cascade read them).
    Frame(Vec<Sub>),
    Check(Box<CheckReq>),
}

/// The memory rule (NATIVE-DESIGN.md 7d): pages the executor's work writes
/// are its own after their first upload; every other page its commands name
/// is uploaded at the submission when its contents changed.
#[derive(Default)]
struct Rule {
    own: Pages,
    /// `own_ww`: the pages the executor's work wrote in this frame (their write-watch marks
    /// dropped then).
    own_now: Pages,
    /// The bytes the executor's work wrote in this frame (guest addresses): kept when a snapshot's
    /// copy of such a page is applied (`Snap::own_merge`).
    own_now_bytes: Pages,
    /// Pages not owned: the hash of the mirror's copy (0: unreadable). Looked up for every page
    /// the walk's large spans and the snapshots' spans hold (`PageMap`: SipHash, or main's fast
    /// hasher with `DS_NATIVE_EXEC_FAST_MAPS=1`). Never iterated: the order changes nothing.
    hashes: PageMap<u64>,
    /// Pages checked in this submission (intervals: many of its commands
    /// name the same large ranges).
    checked: Pages,
    /// Pages written since the last sync, and the writes in walk order:
    /// (first page, end page, writer: a program's hash, 0 the CP).
    written: Pages,
    /// The bytes the frame's writes cover (guest addresses, `rewrite_held`).
    written_bytes: Pages,
    log: Vec<(u64, u64, u64)>,
    /// Read ranges whose pages are all static and hashed (since the last
    /// sync): not walked again outside the compared frame.
    memo: HashSet<(u64, u64)>,
    /// Every frame drawn: each read range's sample (`sample_hash`) as last
    /// walked or kept.
    samples: HashMap<(u64, u64), u64>,
    /// Per MiB: a bit for each of its pages that is hashed or owned.
    known: PageMap<[u64; 4]>,
    /// The hash of each page the last sync wrote into the mirror.
    synced: HashMap<u64, u64>,
    /// The compared frame: each program's first dispatch's read-only ranges
    /// and the pages of them that were unreadable.
    inputs: HashMap<u64, (Vec<(u64, u64)>, u64)>,
    /// Pages left-out work writes, and pages work that read them wrote.
    tainted: Pages,
    /// The same of images, by base address.
    tainted_bases: HashSet<u64>,
    /// Where taint came from: page intervals and image bases with their
    /// origin (bit 63: a root, the left-out work's label; else the tainted
    /// program whose output it is), each tainted program's root, the roots'
    /// labels.
    /// The origin of the taint of each 64 KiB chunk tainted (its first). A list of every taint's
    /// range, scanned for each tainted command's ranges, took ~575 ms a flip of the title's walk
    /// in gameplay at the gate (100,000 entries, ~15,000 commands a frame), run -163925.
    origin_chunks: HashMap<u64, (bool, u64)>,
    origin_bases: HashMap<u64, (bool, u64)>,
    taint_root: HashMap<u64, u32>,
    root_labels: Vec<String>,
    root_ids: HashMap<String, u32>,
}

/// The walk's page maps (`Rule::hashes`, `Rule::known`) on main's fast hasher
/// (`DS_NATIVE_EXEC_FAST_MAPS=0`: SipHash). The walk takes ~27% less time. Until the submissions'
/// start snapshots were taken on main's command processor (`cp_begins`) the faster walk brought
/// out single scene-black frames at the title and menu in every run (NATIVE-TRIED.md,
/// 2026-11-29); with them, none.
fn fast_maps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_FAST_MAPS").ok().as_deref() != Some("0"))
}

/// The walk's page maps' hasher (`fast_maps`).
#[derive(Clone)]
struct PageMapHasher(Option<std::collections::hash_map::RandomState>);

impl Default for PageMapHasher {
    fn default() -> Self {
        PageMapHasher(if fast_maps() { None } else { Some(Default::default()) })
    }
}

enum PageHasher {
    Fast(crate::gpu::fx::FxHasher),
    Sip(std::collections::hash_map::DefaultHasher),
}

impl std::hash::Hasher for PageHasher {
    fn write(&mut self, b: &[u8]) {
        match self {
            PageHasher::Fast(h) => h.write(b),
            PageHasher::Sip(h) => h.write(b),
        }
    }
    fn write_u64(&mut self, i: u64) {
        match self {
            PageHasher::Fast(h) => h.write_u64(i),
            PageHasher::Sip(h) => h.write_u64(i),
        }
    }
    fn finish(&self) -> u64 {
        match self {
            PageHasher::Fast(h) => h.finish(),
            PageHasher::Sip(h) => h.finish(),
        }
    }
}

impl std::hash::BuildHasher for PageMapHasher {
    type Hasher = PageHasher;
    fn build_hasher(&self) -> PageHasher {
        match &self.0 {
            None => PageHasher::Fast(Default::default()),
            Some(s) => PageHasher::Sip(std::hash::BuildHasher::build_hasher(s)),
        }
    }
}

type PageMap<V> = HashMap<u64, V, PageMapHasher>;

impl Rule {
    /// A page that was neither hashed nor owned now is one of them.
    fn note_known(&mut self, p: u64) {
        let b = self.known.entry(p >> 8).or_insert([0; 4]);
        b[((p >> 6) & 3) as usize] |= 1 << (p & 63);
    }

    /// The hash of a page not owned (a new page counted).
    /// The pages of bytes copied from guest memory at `a` into an upload,
    /// those not its own (own pages carry no hash), hashed as copied.
    fn hash_copied(&mut self, a: u64, v: &[u8]) {
        if a & (PAGE - 1) != 0 {
            return;
        }
        for (k, pg) in v.chunks_exact(PAGE as usize).enumerate() {
            let p = (a >> 12) + k as u64;
            if !self.own.contains(p) {
                self.set_hash(p, bytes_hash(pg));
            }
        }
    }

    fn set_hash(&mut self, p: u64, h: u64) {
        if self.hashes.insert(p, h).is_none() {
            self.note_known(p);
        }
    }

    /// Nothing known of the mirror any more (the uploads of the frames it sat
    /// out dropped): every page hashed again and uploaded at its next use.
    fn forget_all(&mut self) {
        self.hashes.clear();
        self.known.clear();
        self.memo.clear();
        self.samples.clear();
        self.checked = Pages::default();
        self.synced.clear();
    }

    /// A page whose copy in the mirror is not known any more (its upload
    /// dropped): hashed again and uploaded at its next use.
    fn forget(&mut self, p: u64) {
        if self.hashes.remove(&p).is_some() {
            if let Some(b) = self.known.get_mut(&(p >> 8)) {
                b[((p >> 6) & 3) as usize] &= !(1 << (p & 63));
            }
        }
        self.memo.clear();
    }
}

#[derive(Default, Clone)]
struct FStats {
    /// Writes logged by `DS_NATIVE_EXEC_WATCH_WRITE`.
    watch_writes: u64,
    /// `batch_census`: the draw before; [draws, the same state as the draw before, runs ended,
    /// images the same, buffer ranges the same, loads the same, loads one delta on, indirect
    /// arguments one stride on, indirect, all three the same]; the current run's length; runs by
    /// length (2, 3-4, 5-8, 9-16, 17-64, 65+); user and record words differing (0, 1, 2, 3-4, 5-8,
    /// 9+); by program pair [draws, user words, record words, images the same, images and ranges].
    bc_prev: Option<Box<BcDraw>>,
    bc: [u64; 10],
    bc_run: u64,
    bc_runs: [u64; 6],
    bc_user: [u64; 6],
    bc_rec: [u64; 6],
    bc_pairs: HashMap<(u64, u64), [u64; 5]>,
    /// Loads read on the GPU whose words lay outside the takes' window (`Front::take_gpu_load`).
    gpu_loads_outside: u64,
    /// Indirect draws whose arguments `DS_NATIVE_EXEC_TRACE_DEPTH` logged.
    arg_traces: u64,
    /// Fast-clear ops after writes that reached metadata (`fast_clears`).
    fast_clears: u64,
    /// Draws whose stages were not recorded whole, reported (`draw_end`).
    whole_reports: u64,
    /// Every frame drawn: the left-out programs logged once each, by (program or vertex
    /// program, pixel program or a kind, why), at most 96.
    left_out_logged: HashSet<(u64, u64, &'static str)>,
    /// Draws whose vertex stage's chains `DS_NATIVE_EXEC_TRACE_DEPTH` logged.
    chain_traces: u64,
    /// Draws into the traced depth surface walked in the checked frame
    /// (`depth_bisect_on`).
    depth_walked: u64,
    /// Traced dispatches whose read ranges were dumped (`DS_NATIVE_EXEC_TRACE`
    /// with `DS_NATIVE_EXEC_TRACE_DEPTH`, the first checked frame only).
    copy_dumps: u64,
    /// Indexed draws into the traced depth whose inputs were dumped.
    draw_dumps: u64,
    /// Traced dispatches left out for buffers outside the span, reported.
    span_reports: u64,
    /// The held frames' records written again, those that came out
    /// otherwise, uploads copied again, and pages it read that changed after
    /// the walk (`rewrite_held`).
    held_records: u64,
    held_changed: u64,
    held_refreshed: u64,
    held_late_pages: u64,
    /// The held frame's unwritten parts of pages its work writes, uploaded
    /// before it.
    held_first: u64,
    /// Snapshots applied, those whose label was never seen set, the load
    /// words and upload bytes they changed (`release`).
    snaps_taken: u64,
    snaps_missed: u64,
    /// Every frame drawn: wait snapshots dropped past `SNAPS_MAX`.
    snaps_dropped: u64,
    /// `DS_NATIVE_EXEC_DRIFT`: checks made without a sync before them.
    drift_checks: u64,
    /// Read pages hashed: of the frame allocators (or no owner), static ones walked again for a
    /// changed sample, other static ones (not known yet or the compared frame); and bytes by
    /// range base for ranges of 64 pages or more (diagnosis).
    hashed_framed: u64,
    hashed_forced: u64,
    hashed_other: u64,
    hashed_by: HashMap<(u64, u64), (u64, u64)>,
    /// The write watch as the detector: spans looked at, those hashed whole instead (no quiet
    /// look or memory it cannot tell), pages hashed for being written and pages left as unchanged.
    ww_looks: u64,
    ww_fallbacks: u64,
    /// The mirror's pages the walk let the executor give back (`Front::begin`).
    mirror_released: u64,
    /// `own_ww`: own pages read from guest memory again for a CPU write, the looks put off for
    /// a take of main's under way, and the time the looks took.
    own_cpu: u64,
    own_looks_missed: u64,
    ns_own_cpu: u64,
    ww_written: u64,
    ww_unchanged: u64,
    /// Diagnosis: queries of the write watch over large hashed ranges, the pages they covered and
    /// those marked written, and the queries it could not answer.
    ww_probes: u64,
    ww_seen: u64,
    ww_marked: u64,
    ww_untold: u64,

    /// Every frame drawn: flips at which the title waited for the executor (`LAG_FLIPS`), the
    /// time, and the waits that ended at `LAG_WAIT_MAX`.
    lag_waits: u64,
    lag_wait: Duration,
    /// Those of 50 ms or more.
    long_lag_waits: u64,
    lag_timeouts: u64,
    snap_words: u64,
    snap_bytes: u64,
    subs: u64,
    dispatches: u64,
    skipped: BTreeMap<&'static str, u64>,
    writes: u64,
    waits: u64,
    reg_waits: u64,
    fills: u64,
    copies: u64,
    timestamps: u64,
    other: BTreeMap<u32, u64>,
    /// EVENT_WRITE's event types (0x100: ACQUIRE_MEM), counted.
    events: BTreeMap<u32, u64>,
    /// Draws for the executor, and those left out by why.
    draws: u64,
    /// Of those, joined to the draw before them as one more record (`Front::join_draw`).
    draws_joined: u64,
    draw_skips: BTreeMap<&'static str, u64>,
    upload_pages: u64,
    upload_bytes: u64,
    hashed: u64,
    capped: u64,
    /// Static pages not hashed again (outside the compared frame).
    kept: u64,
    /// Static read ranges not walked again (the memo).
    kept_ranges: u64,
    /// `exec_takes`: ranges listed for the executor's take.
    take_ranges: u64,
    /// (`take_dedupe`: of them met again in their stretch, not listed again.)
    take_ranges_again: u64,
    /// Every frame drawn: read ranges walked whole again for a changed sample.
    sample_walks: u64,
    unreadable: u64,
    dropped: u64,
    ns: u64,
    /// Of `ns`: the descriptors' ranges, the rule's walk, the copies; pages
    /// the walk visited for writable and read-only ranges.
    ns_ranges: u64,
    ns_take: u64,
    ns_upload: u64,
    /// Of `ns`: the wait snapshots (their ranges and `snap_add`), the own loads, the fast clears
    /// and image fills of written ranges.
    ns_snap: u64,
    ns_own: u64,
    ns_fill: u64,
    /// Of `ns`: draws' rule and copies (`ns_take` and `ns_upload` are dispatches').
    ns_take_draws: u64,
    ns_upload_draws: u64,
    /// Of the hook's time: sending submissions to the executor (its waits for room among it).
    ns_send: u64,
    /// `stream_ops`: parts of submissions sent before their end.
    streamed: u64,
    /// The frame windows' marks (`window_mark`): the counters at the last, and when.
    window_prev: [u64; 7],
    window_at: Option<Instant>,
    /// `DS_NATIVE_EXEC_FLIPLOG`: the counters at the last flip logged, and when.
    fliplog_prev: [u64; 13],
    fliplog_parts: [u64; 11],
    fliplog_at: Option<Instant>,

    walked_w: u64,
    walked_r: u64,
}

/// The title-side state (under the shadow's lock).
pub struct Front {
    tx: SyncSender<Msg>,
    rule: Rule,
    queue: u32,
    ops: Vec<Op>,
    /// Each queue's last submission's op count (`walk_lists`).
    ops_hint: HashMap<u32, usize>,
    upload_bytes: u64,
    flips: u64,
    /// A held check at the next submission: Some(compare).
    check_due: Option<bool>,
    checks: u64,
    /// A sync hold succeeded at the last flip: the next flip's hold compares.
    compare_next: bool,
    /// A hold's reply did not come in time: the executor is behind and its
    /// state and this side's no longer match. Nothing is held until that
    /// reply comes (`pending`), then a sync, and nothing is compared before
    /// a sync succeeds. (A held flip waiting on a stuck executor froze the
    /// game: in 2-1 its GPU ran at 100% for minutes at the first checked
    /// frame.)
    resync: bool,
    /// The sync once the missed reply came.
    resync_now: bool,
    /// The every-frame executor sits out frames for memory (`EXEC_PAUSED` as
    /// the last flip found it).
    paused: bool,
    /// The missed reply's receiver, while it has not come.
    pending: Option<Receiver<CheckRep>>,
    /// This frame is the compared one (since a sync): every page it names
    /// is hashed at every submission, ranges up to `EXACT_CAP`.
    exact: bool,
    /// The run folder's draw and copy dumps were taken (in the first checked
    /// frame that had any: later frames' would mix with them).
    dumps_done: bool,
    /// The bisection's draw was traced (`depth_bisect_on`).
    target_dumped: bool,
    /// Checked frames with over 1,000 draws into the traced depth so far, and the
    /// ranges their dumps wrote (each once: draws share buffers).
    depth_frames: u64,
    dumped: HashSet<(u64, u64)>,
    /// The engine's frame allocators (IDs, `engine::owner`): their pages are
    /// hashed at every submission in every frame.
    frame_ids: Vec<u8>,
    /// Unreadable pages the last `take` met.
    last_unreadable: u64,
    /// Flips sent to the executor (a wait's epoch counts these: the executor
    /// receives no flips of frames it does not run).
    flips_sent: u64,
    /// The images the command being walked names, by owning allocator; the
    /// left-out image dispatches counted by the set of them (a census for
    /// stage 2: textures come from guest memory, render targets do not).
    cmd_owners: Vec<u8>,
    image_census: HashMap<Vec<u8>, u64>,
    /// Each heap index's image base ((storage, index) -> base).
    idx_base: HashMap<(bool, u32), u64>,
    /// The stages of the draw being walked.
    stages: Vec<Stage>,
    /// The COND_EXEC word the packets being walked run under (`cond`).
    cond: Option<u64>,
    /// Traced programs' read ranges and their hashes at the walk (`DS_NATIVE_EXEC_TRACE`).
    traced_ranges: Vec<(u64, u64, u64, u64)>,
    /// Each fast-clear metadata block the draws bound and its surface
    /// (`fast_clears`; the last binding of an address wins).
    metas: BTreeMap<u64, (crate::gpu::images::ImageKey, [u32; 2])>,
    /// The 64 KiB blocks holding a metadata block's start or a layer's (`fast_clears` looks at
    /// `metas` only for a write over one of them: the search for every range every dispatch
    /// writes was ~5% of the walk's thread in heavy views, run -062400). Only added to.
    meta_blocks: crate::gpu::fx::Set<u64>,
    /// The images' bases the heap's views and the draws' targets name
    /// (`image_fills`).
    image_bases: BTreeSet<u64>,
    /// COND_EXECs walked, and CP effects under one that the executor
    /// performs anyway (conditional rendering discards draws and
    /// dispatches only).
    conds: u64,
    cond_effects: u64,
    /// The checked frame's submissions until its flip (`hold_frame`), the
    /// pages it read, and whether its flip was walked.
    held: Vec<Sub>,
    frame_read: Pages,
    release_due: bool,
    /// The held frame made again at its flip, waiting for the check to be
    /// sent with the heap indices its records named (`release`).
    rewritten: bool,
    pending_views: (Vec<(u32, [u32; 8], View)>, Vec<(u32, [u32; 4], bool)>),
    /// Each queue's latest wait's snapshot in the held frame (`SNAPS`).
    snap_of: HashMap<u32, usize>,
    /// The submission walked: its index on main's queue (`Snap::cp`), and its start snapshot.
    sub_index: u64,
    /// `exec_takes`: the window's page ranges the command being walked reads or writes.
    take_pages: Vec<(u64, u64)>,
    /// `take_dedupe`: the take ranges listed in the stretch so far, a table by the range (each
    /// entry stamped with the stretch's number, `take_gen`, from 1): one met again in the same
    /// stretch is not listed again.
    take_seen: Box<[(u64, u64, u32)]>,
    take_gen: u32,
    /// `merged_takes`: the take ranges of the stretch of the submission since its start or its last
    /// wait, and where in `ops` the stretch began.
    stretch_takes: Vec<(u64, u64)>,
    stretch_start: usize,
    /// The takes' stamp of this submission (`take_stamp_sub`).
    take_stamp: u64,
    /// The look clock at the title's hand-over of this submission (`shadow::CUR_H`).
    load_h: u64,
    sub_snap: Option<usize>,
    /// The own ranges handed to this submission's snapshots (`own_to_snaps`), by the count of the
    /// executor's writes the walk had met (`own_now_ver`) and the wait snapshot in force.
    own_memo: HashSet<(u64, u64, u64, usize)>,
    own_now_ver: u64,
    dead: bool,
    stats: FStats,
}

impl Front {
    /// The title's flips walked so far (`shadow::submit`'s timeline).
    pub(super) fn title_flips(&self) -> u64 {
        self.flips
    }

    pub fn new() -> Front {
        let _ = ::native::exec::THREAD_START.set(crate::thread::pin_native);
        let (tx, rx) = sync_channel::<Msg>(4096);
        std::thread::Builder::new()
            .name("native-exec".into())
            .spawn(move || {
                EXEC_TID.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
                crate::thread::pin_native();
                run(rx)
            })
            .expect("native executor thread");
        crate::info!("native exec: on (stage 1: compute dispatches that bind buffers only, CP writes, waits, DMA copies and fills on the native device beside the translated renderer; every {} flips a held sync and a held check of the frame after it)", check_every());
        if ww_wanted() {
            super::ww::enable(SPAN_BASE, SPAN_END);
        }
        Front { take_pages: Vec::new(), take_seen: vec![(0, 0, 0); 1024].into_boxed_slice(), take_gen: 1, stretch_takes: Vec::new(), stretch_start: 0, take_stamp: 0, load_h: 0, tx, rule: Rule::default(), queue: 0, ops: Vec::new(), ops_hint: HashMap::new(), upload_bytes: 0, flips: 0, check_due: None, checks: 0, compare_next: false, resync: false, resync_now: false, paused: false, pending: None, exact: false, dumps_done: false, target_dumped: false, depth_frames: 0, dumped: HashSet::new(), frame_ids: Vec::new(), last_unreadable: 0, flips_sent: 0, cmd_owners: Vec::new(), image_census: HashMap::new(), idx_base: HashMap::new(), stages: Vec::new(), cond: None, traced_ranges: Vec::new(), metas: BTreeMap::new(), meta_blocks: Default::default(), image_bases: BTreeSet::new(), conds: 0, cond_effects: 0, held: Vec::new(), frame_read: Pages::default(), release_due: false, rewritten: false, pending_views: (Vec::new(), Vec::new()), snap_of: HashMap::new(), sub_index: 0, sub_snap: None, own_memo: HashSet::new(), own_now_ver: 0, dead: false, stats: FStats::default() }
    }

    /// Whether the checked frame's flip was walked and its held submissions
    /// wait to be made again (`rewrite_held`).
    pub fn release_due(&self) -> bool {
        self.release_due && !self.rewritten && !self.held.is_empty()
    }

    /// Pages of `ranges` (not the executor's own) the work after snapshot
    /// `k`'s wait reads; copied at once when its label is set already (this
    /// submission is not main's yet: nothing can have reused them).
    /// Returns true when the snapshot, its label not yet set, took them (every frame drawn): the
    /// walk then need not hash those it reads.
    fn snap_add(&mut self, k: usize, ranges: &[(u64, u64)]) -> bool {
        let max = SNAPS.lock().get(&k).map_or(u64::MAX, |s| s.max_range);
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for &(a, n) in ranges {
            if n == 0 || n > max || !in_span(a, n) {
                continue;
            }
            let (p0, p1) = (a >> 12, ((a + n - 1) >> 12) + 1);
            spans.extend(self.rule.own.gaps(p0, p1));
        }
        let mut g = SNAPS.lock();
        if let Some(s) = g.get_mut(&k) {
            // (Every frame drawn: a snapshot whose label is set already takes nothing more. The
            // CPU is done with what the work after it reads, and the walk's uploads, sent as they
            // are, hold it. A held frame's are made again at its flip, so there the walk copied
            // them here: with ranges of up to 64 MiB that was ~30 ms a flip on the title's thread
            // at the main menu, 58 GiB in a run.)
            if (s.done || s.taking) && continuous() {
                return false;
            }
            for sp in spans {
                if !s.seen.insert(sp) {
                    continue;
                }
                s.spans.push(sp);
                s.walk_hash.push(std::sync::Arc::new((sp.0..sp.1).map(|p| self.rule.hashes.get(&p).copied().unwrap_or(0)).collect()));
                if s.done {
                    for p in sp.0..sp.1 {
                        if let Some(b) = copy_page(p) {
                            s.copied.insert(p, b);
                        }
                    }
                }
            }
            return continuous() && !s.done;
        }
        false
    }

    /// The held frame's views to send with it, and it waits for the check.
    pub fn keep_views(&mut self, views: Vec<(u32, [u32; 8], View)>, samplers: Vec<(u32, [u32; 4], bool)>) {
        self.pending_views.0.extend(views);
        self.pending_views.1.extend(samplers);
        self.rewritten = true;
    }

    /// The held frame to the executor at the check (main idle: every label
    /// its waits name set): after each wait, its snapshot uploaded and the
    /// uploads and record load words of the work after it taken from the
    /// snapshot; the rest as made again at the flip.
    fn release(&mut self) {
        let snaps = std::mem::take(&mut *SNAPS.lock());
        self.snap_of.clear();
        let (mut taken, mut missed, mut words, mut bytes_patched) = (0u64, 0u64, 0u64, 0u64);
        let word = |si: usize, a: u64| -> Option<u32> {
            let s = snaps.get(&si).filter(|s| s.done)?;
            let page = s.copied.get(&(a >> 12))?;
            let o = (a & (PAGE - 1)) as usize;
            (o + 4 <= page.len()).then(|| u32::from_le_bytes([page[o], page[o + 1], page[o + 2], page[o + 3]]))
        };
        let patch = |rec: &mut RecRef, si: usize, words: &mut u64| {
            let pre = rec.pre.clone();
            for &(at, a, n) in &pre.srcs.loads {
                for k in 0..n {
                    let i = (at + k) as usize;
                    if let (Some(v), Some(&d)) = (word(si, a + 4 * k as u64), rec.words().get(i)) {
                        if d != v {
                            rec.words_mut()[i] = v;
                            *words += 1;
                        }
                    }
                }
            }
        };
        let mut held = std::mem::take(&mut self.held);
        for sub in held.iter_mut() {
            let ops = std::mem::take(&mut sub.ops);
            let mut out = Vec::with_capacity(ops.len());
            let mut cur: Option<usize> = None;
            for mut o in ops {
                match &mut o {
                    Op::SnapMark(k) => {
                        cur = Some(*k);
                        match snaps.get(&*k) {
                            Some(s) if s.done => {
                                taken += 1;
                                let items: Vec<(u64, Vec<u8>)> = s.copied.iter().map(|(p, b)| (p << 12, b.to_vec())).collect();
                                let bytes: u64 = items.iter().map(|i| i.1.len() as u64).sum();
                                sub.upload_bytes += bytes;
                                out.push(Op::Upload(items));
                            }
                            _ => missed += 1,
                        }
                        continue;
                    }
                    Op::Upload(items) => {
                        if let Some(s) = cur.and_then(|k| snaps.get(&k)).filter(|s| s.done) {
                            for (a, v) in items.iter_mut() {
                                let (a0, n) = (*a, v.len() as u64);
                                let mut p = a0 >> 12;
                                while p << 12 < a0 + n {
                                    if let Some(page) = s.copied.get(&p) {
                                        let (s0, s1) = ((p << 12).max(a0), ((p + 1) << 12).min(a0 + n));
                                        let (from, to) = ((s0 - (p << 12)) as usize, (s0 - a0) as usize);
                                        let len = (s1 - s0) as usize;
                                        v[to..to + len].copy_from_slice(&page[from..from + len]);
                                        bytes_patched += len as u64;
                                    }
                                    p += 1;
                                }
                            }
                        }
                    }
                    Op::Dispatch(d) => {
                        if let (Some(si), false) = (d.snap, d.loads_done) {
                            d.loads_done = true;
                            patch(&mut d.rec, si, &mut words);
                        }
                    }
                    Op::Draw(d) => {
                        if let (Some(si), false) = (d.snap, d.loads_done) {
                            d.loads_done = true;
                            patch(&mut d.vs.2, si, &mut words);
                            if let Some(ps) = d.ps.as_mut() {
                                patch(&mut ps.2, si, &mut words);
                            }
                        }
                    }
                    _ => {}
                }
                out.push(o);
            }
            sub.ops = out;
        }
        self.held = held;
        self.stats.snaps_taken += taken;
        self.stats.snaps_missed += missed;
        self.stats.snap_words += words;
        self.stats.snap_bytes += bytes_patched;
        self.rewritten = false;
        let (v, s) = std::mem::take(&mut self.pending_views);
        self.send_held(v, s);
    }

    /// The held frame's records written again as the title's memory holds
    /// them now (`rewrite`: the shadow's writer, true when written), its
    /// uploads copied again, and the pages it read that changed since put
    /// before its work.
    pub fn rewrite_held(&mut self, mut rewrite: impl FnMut(&'static Writer<'static>, &[u32], u64, &mut [u32]) -> bool) {
        for (i, &(h, base, n, before)) in self.traced_ranges.iter().enumerate() {
            let now = if readable(base, n) { fnv(unsafe { std::slice::from_raw_parts(base as *const u32, (n / 4) as usize) }) } else { 0 };
            crate::info!("native exec: trace {h:016x} #{i}: {base:#x}+{n:#x} at the flip {}", if now == before { "the same" } else { "changed" });
        }
        self.traced_ranges.clear();
        let mut held = std::mem::take(&mut self.held);
        // (Pages it read that changed after the walk hashed them, not its own: found and copied
        // before the frame's own uploads are refreshed. Those run after these (each queue's
        // first submission takes these first), so a page's hash is then that of its refreshed
        // bytes; found after the refresh, a page it refreshed no longer looked changed and a
        // queue that read it before its upload's place read the mirror's older copy: 4-2's
        // output went from ~0.5/255 to ~3/255.)
        let mut ups: Vec<u64> = Vec::new();
        for (p0, p1) in self.frame_read.intervals() {
            for (g0, g1) in self.rule.own.gaps(p0, p1) {
                for p in g0..g1 {
                    let a = p << 12;
                    if readable(a, PAGE) {
                        let h = page_hash(a);
                        if self.rule.hashes.get(&p) != Some(&h) {
                            ups.push(p);
                            self.rule.set_hash(p, h);
                        }
                    }
                }
            }
        }
        self.frame_read = Pages::default();
        let late_pages = ups.len() as u64;
        let saved = std::mem::take(&mut self.ops);
        let saved_bytes = self.upload_bytes;
        self.upload(ups);
        let late: Vec<(u64, Vec<u8>)> = std::mem::replace(&mut self.ops, saved).into_iter().flat_map(|o| if let Op::Upload(v) = o { v } else { Vec::new() }).collect();
        self.upload_bytes = saved_bytes;
        let (mut recs, mut changed, mut refreshed) = (0u64, 0u64, 0u64);
        let mut buf: Vec<u32> = Vec::new();
        let mut redo = |w: &'static Writer<'static>, rec: &mut RecRef| {
            buf.clear();
            buf.extend_from_slice(rec.words());
            recs += 1;
            let pre = rec.pre.clone();
            if rewrite(w, &pre.user, pre.addr, &mut buf) && buf.as_slice() != rec.words() {
                let m = rec.words_mut();
                m.clear();
                m.extend_from_slice(&buf);
                changed += 1;
            }
        };
        for sub in held.iter_mut() {
            for op in sub.ops.iter_mut() {
                match op {
                    Op::Dispatch(d) => {
                        let w = d.w;
                        redo(w, &mut d.rec);
                    }
                    Op::Draw(d) => {
                        if let (::native::exec::DrawArgs::Indirect { args, .. }, true) = (d.plan.args, guard_read()) {
                            let p0 = args >> 12;
                            d.args_after = self.rule.log.get(d.args_log_at..).unwrap_or(&[]).iter().filter(|(f, e, _)| *f <= p0 && p0 < *e).map(|&(_, _, w)| w).collect();
                        }
                        let w = d.vs.1;
                        redo(w, &mut d.vs.2);
                        if let Some(ps) = d.ps.as_mut() {
                            let w = ps.1;
                            redo(w, &mut ps.2);
                        }
                    }
                    Op::Upload(items) => {
                        for (a, v) in items.iter_mut() {
                            if readable(*a, v.len() as u64) {
                                unsafe { std::ptr::copy_nonoverlapping(*a as *const u8, v.as_mut_ptr(), v.len()) };
                                refreshed += 1;
                                self.rule.hash_copied(*a, v);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // (The parts of pages the frame's work writes that none of its writes cover, uploaded
        // again before any of its work on a queue of their own the executor steps first (the
        // title's are 0x20 and up and the graphics ring's u32::MAX): their bytes are the same
        // before and after the frame's work, while a page's upload comes where its first writer
        // is, and a queue the title released early read the page before that. In 2-1 the spawn
        // dispatches on queue 0x20 read zeros where their arguments, written in earlier frames,
        // sat in a page queue 0x50's work wrote other parts of after its signal. The whole page
        // there put main's later writes before readers that come first: the gate's differing
        // pages rose by ~1,200.)
        let mut first: Vec<(u64, Vec<u8>)> = Vec::new();
        for sub in held.iter() {
            for op in sub.ops.iter() {
                if let Op::Upload(items) = op {
                    for (a, v) in items {
                        let end = *a + v.len() as u64;
                        if v.is_empty() || !self.rule.written.overlaps(*a >> 12, ((end - 1) >> 12) + 1) {
                            continue;
                        }
                        for (g0, g1) in self.rule.written_bytes.gaps(*a, end) {
                            first.push((g0, v[(g0 - *a) as usize..(g1 - *a) as usize].to_vec()));
                        }
                    }
                }
            }
        }
        if !first.is_empty() {
            let bytes: u64 = first.iter().map(|i| i.1.len() as u64).sum();
            self.stats.held_first += first.len() as u64;
            held.insert(0, Sub { queue: 0, ops: vec![Op::Upload(first)], upload_bytes: bytes });
        }
        // (Each queue's first held submission takes them first.)
        let mut seen: HashSet<u32> = HashSet::new();
        for sub in held.iter_mut() {
            if !late.is_empty() && seen.insert(sub.queue) {
                let bytes: u64 = late.iter().map(|i| i.1.len() as u64).sum();
                sub.ops.insert(0, Op::Upload(late.clone()));
                sub.upload_bytes += bytes;
            }
        }
        self.held = held;
        self.stats.held_records += recs;
        self.stats.held_changed += changed;
        self.stats.held_refreshed += refreshed;
        self.stats.held_late_pages += late_pages;
    }

    /// The held frame to the executor, after the heap indices its records
    /// written again named.
    pub fn send_held(&mut self, views: Vec<(u32, [u32; 8], View)>, samplers: Vec<(u32, [u32; 4], bool)>) {
        self.release_due = false;
        let mut held = std::mem::take(&mut self.held);
        if !views.is_empty() || !samplers.is_empty() {
            for (i, t, v) in &views {
                let base = ((t[0] as u64) << 8) | (((t[1] & 0xFF) as u64) << 40);
                self.idx_base.insert((v.storage, *i), base);
            }
            if let Some(first) = held.first_mut() {
                first.ops.insert(0, Op::Views(views, samplers));
            }
        }
        let bytes: u64 = held.iter().map(|s| s.upload_bytes).sum();
        let t0 = Instant::now();
        while QUEUED_BYTES.load(Ordering::Relaxed) > queued_max() && t0.elapsed() < give_up_after() && !EXEC_STOP.load(Ordering::Relaxed) && !EXEC_STARVED.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_micros(500));
        }
        QUEUED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if !self.send(Msg::Frame(held)) {
            QUEUED_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    /// A submission begins (the held check first when one is due; the held
    /// frame before it, once main's queues are idle: every label it waited
    /// for set).
    pub fn begin(&mut self, queue: u32) {
        if alone() {
            exec_ready_wait();
        }
        if let Some(compare) = self.check_due.take() {
            if self.rewritten {
                for q in crate::gpu::queue_ids() {
                    crate::gpu::enqueue(q, Vec::new(), Some(crate::gpu::Ctl::Finish));
                }
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_secs(5) && !crate::gpu::shutting_down() && !crate::gpu::queues_idle() {
                    std::thread::sleep(Duration::from_micros(200));
                }
                self.release();
            }
            self.hold_check(compare);
        }
        self.queue = queue;
        if walk_lists() && self.ops.capacity() == 0 {
            if let Some(&n) = self.ops_hint.get(&queue) {
                self.ops.reserve(n.min(1 << 15));
            }
        }
        self.ops.clear();
        self.upload_bytes = 0;
        self.take_stamp = LOOK_CLOCK.load(Ordering::SeqCst);
        self.rule.checked = Pages::default();
        self.own_memo.clear();
        // (Main's index for this submission: its queue's count when the walk began, the walk
        // coming first in `gpu::submit`.)
        self.sub_index = crate::gpu::queue_counts(queue).map_or(0, |c| c.0) + 1;
        self.sub_snap = None;
        // (The mirror's pages the executor proposes to give back, untouched since: the rule
        // forgets them, so the walk uploads them again when next met, and the executor unbinds
        // them in this submission's order, `Op::MirrorRelease`.)
        if mirror_trim_on() && self.active() {
            let props = std::mem::take(&mut *MIRROR_PROPOSED.lock());
            let t = touch_map();
            let per = 1u64 << (TOUCH_SHIFT - 12);
            let mut confirmed: Vec<u64> = Vec::new();
            for (at, gs) in props {
                for g in gs {
                    let last = t.get(g as usize).map_or(u32::MAX, |e| e.load(Ordering::Relaxed)) as u64;
                    if last < at {
                        // (Pages the executor's work wrote hold its results, which guest memory
                        // may not: kept.)
                        let p0 = (SPAN_BASE >> 12) + g * per;
                        if self.rule.own.overlaps(p0, p0 + per) || self.rule.own_now.overlaps(p0, p0 + per) {
                            MIRROR_KEPT_OWN.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        confirmed.push(g);
                    }
                }
            }
            if !confirmed.is_empty() {
                for &g in &confirmed {
                    let p0 = (SPAN_BASE >> 12) + g * per;
                    for p in p0..p0 + per {
                        self.rule.hashes.remove(&p);
                    }
                    self.rule.own.remove(p0, p0 + per);
                    self.rule.known.remove(&(p0 >> 8));
                }
                self.rule.memo.clear();
                self.rule.samples.clear();
                self.stats.mirror_released += confirmed.len() as u64;
                self.ops.push(Op::MirrorRelease(confirmed));
            }
        }
        // (Own pages a snapshot took for a CPU write: guest memory's from here, unless the
        // executor's work wrote them again in this frame.)
        if own_ww() {
            let back = std::mem::take(&mut *OWN_RETURNED.lock());
            for p in back {
                if self.rule.own.contains(p) && !self.rule.own_now.contains(p) {
                    self.rule.own.remove(p, p + 1);
                    self.rule.hashes.remove(&p);
                    self.stats.own_cpu += 1;
                }
            }
        }
        // (Every frame drawn: a snapshot at the submission's start, taken when main's command
        // processor begins it: the CPU writes some of what its work reads after submitting, with
        // no wait before that work: 316 record words patched by them at the gate's load, run
        // -181500, 43 before.)
        if continuous() && self.active() && sub_snaps() && !exec_takes() {
            WATCHER.get_or_init(|| {
                std::thread::Builder::new().name("native-snaps".into()).spawn(watch).expect("snapshot watcher");
            });
            let index = self.sub_index;
            let k = SNAP_NEXT.fetch_add(1, Ordering::Relaxed);
            let mut g = SNAPS.lock();
            g.insert(k, Snap { addr: 0, wide: false, func: 0, reference: 0, mask: 0, created: Instant::now(), walk_value: None, spans: Vec::new(), seen: HashSet::new(), walk_hash: Vec::new(), copied: HashMap::new(), taking: false, done: false, cp: Some((queue, index)), label: false, max_range: sub_snap_range_max(), own_spans: Vec::new(), own_seen: HashSet::new(), own_force: Vec::new(), own_force_seen: HashSet::new(), own_merge: Vec::new(), own_merge_seen: HashSet::new(), merged: Vec::new(), late: false, ww_epoch: super::ww::epoch() });
            while g.len() > SNAPS_MAX {
                g.pop_first();
                self.stats.snaps_dropped += 1;
            }
            drop(g);
            if cp_take_on() {
                CP_SNAPS.lock().insert((queue, index), k);
            }
            self.snap_of.insert(queue, k);
            self.sub_snap = Some(k);
            self.ops.push(Op::SnapMark(k));
        }
    }

    /// `own_ww`, before a read of pages [first, end): those of them that are the executor's own
    /// (its work wrote them), in one look at the write watch that does not wait for main's takes
    /// (`ww::peek`), else, one under way, in looks that wait (`ww::dirty`); those the CPU wrote
    /// and the executor's work did not in this frame are read from guest memory again. (A look
    /// with waits for each own part of each range read: the gate's gameplay ran ~1 flip a second,
    /// the executor idle three quarters of it, run -193213. Looked at once a flip: too late for
    /// the frame's reads, the load's geometry broke again, run -194922; once a frame before the
    /// reads: the CPU's later writes in the frame slipped through, screen-wide triangles again in
    /// gameplay, run -195545.)
    /// Every frame drawn (`own_ww`), a read of pages [first, end): those that are the executor's
    /// own and its work did not write earlier in the frame, given to the submission's start
    /// snapshot (and to the wait's snapshot under way, if not taken yet): the snapshot thread
    /// takes those the CPU wrote when main's command processor begins the submission (`own_take`),
    /// which is when main reads them; the walk no longer looks at the write watch itself. (Looked
    /// at by the walk at each read, the gate's gameplay ran ~1-2 flips a second, the title's side
    /// the limit, and the CPU's writes after the walk were missed: screen-wide triangles in some
    /// runs and not others, runs -193810, -200056.)
    /// Every frame drawn, a write to pages [first, end): those already the executor's own from an
    /// earlier frame (not written earlier in this one) that the write watch marks written by the
    /// CPU, given to the submission's start snapshot to take when main's command processor begins
    /// the submission (all of them when the write watch cannot tell now).
    fn own_writes_to_snap(&mut self, first: u64, end: u64) {
        // (The own parts of [first, end): what its gaps leave, less what this frame wrote.)
        let mut parts: Vec<(u64, u64)> = Vec::new();
        let mut cur = first;
        for (g0, g1) in self.rule.own.gaps(first, end) {
            if g0 > cur {
                parts.extend(self.rule.own_now.gaps(cur, g0));
            }
            cur = g1;
        }
        if cur < end {
            parts.extend(self.rule.own_now.gaps(cur, end));
        }
        if parts.is_empty() {
            return;
        }
        let mut pages: Vec<u64> = Vec::new();
        let mut dirty: Vec<u64> = Vec::new();
        for (a, b) in parts {
            dirty.clear();
            if super::ww::peek(a, b, &mut dirty) {
                pages.extend(dirty.iter().copied());
            } else {
                FORCE_LOOKS_FAILED.fetch_add(1, Ordering::Relaxed);
                pages.extend(a..b);
            }
        }
        if pages.is_empty() {
            return;
        }
        let Some(k) = self.sub_snap else { return };
        let mut g = SNAPS.lock();
        // (And to every earlier snapshot not yet taken whose work reads them (`own_spans`): the
        // marks dropped as the walk meets this write were the only sign of the CPU's writes for
        // those reads too, the walk running frames ahead of main's command processor. Dropped
        // only once the submission's own snapshot had looked, every snapshot looked at pages
        // whose marks stayed again and again: ~6.7 M unchanged pages hashed, the executor ~2.5
        // flips a second at the title, run -230349, NATIVE-TRIED.md.)
        // (One copy a page: in the earliest such snapshot, else this submission's own. Snapshots
        // are applied in the order their work runs, so the reads after it see that copy; every
        // snapshot that read a page given one each, the snapshot thread hashed ~17 M unchanged
        // pages in a run and the executor waited 130-170 ms a flip for it, ~1.8 flips a second,
        // runs -000229, -001754.)
        let mut left: Vec<u64> = Vec::with_capacity(pages.len());
        'pages: for &p in &pages {
            for (_, s) in g.range_mut(..k) {
                if s.done || s.taking || s.own_spans.is_empty() {
                    continue;
                }
                if s.own_spans.iter().any(|&(a, b)| a <= p && p < b) {
                    if s.own_force_seen.insert(p) {
                        s.own_force.push(p);
                        FORCE_EARLIER.fetch_add(1, Ordering::Relaxed);
                    }
                    continue 'pages;
                }
            }
            left.push(p);
        }
        if let Some(s) = g.get_mut(&k) {
            if s.done || s.taking {
                return;
            }
            for p in left {
                if s.own_force_seen.insert(p) {
                    s.own_force.push(p);
                }
            }
        }
    }

    fn own_to_snaps(&mut self, first: u64, end: u64) {
        // (A range already handed to this submission's snapshots, with no write of the executor's
        // work since and the same wait snapshot in force, is not handed again: the draws and
        // dispatches of a submission read the same ranges again and again, and this cost the
        // walk ~125-145 ms a gameplay flip, run -051141.)
        let key = (first, end, self.own_now_ver, self.snap_of.get(&self.queue).copied().unwrap_or(usize::MAX));
        if own_memo_on() && !self.own_memo.insert(key) {
            return;
        }
        let mut parts: Vec<(u64, u64)> = Vec::new();
        let mut cur = first;
        for (g0, g1) in self.rule.own.gaps(first, end) {
            if g0 > cur {
                parts.extend(self.rule.own_now.gaps(cur, g0));
            }
            cur = g1;
        }
        if cur < end {
            parts.extend(self.rule.own_now.gaps(cur, end));
        }
        // (The pages this frame's work wrote, with the bytes it wrote in each: `Snap::own_merge`.)
        let mut merge: Vec<(u64, Vec<(u32, u32)>)> = Vec::new();
        if self.sub_snap.is_some() && self.rule.own_now.overlaps(first, end) {
            let mut cur = first;
            let mut now_parts: Vec<(u64, u64)> = Vec::new();
            for (g0, g1) in self.rule.own_now.gaps(first, end) {
                if g0 > cur {
                    now_parts.push((cur, g0));
                }
                cur = g1;
            }
            if cur < end {
                now_parts.push((cur, end));
            }
            'outer: for (a, b) in now_parts {
                for pg in a..b {
                    if merge.len() >= 256 {
                        break 'outer;
                    }
                    let (pa, pe) = (pg << 12, (pg + 1) << 12);
                    let mut keep: Vec<(u32, u32)> = Vec::new();
                    let mut c = pa;
                    for (g0, g1) in self.rule.own_now_bytes.gaps(pa, pe) {
                        if g0 > c {
                            keep.push(((c - pa) as u32, (g0 - pa) as u32));
                        }
                        c = g1;
                    }
                    if c < pe {
                        keep.push(((c - pa) as u32, (pe - pa) as u32));
                    }
                    merge.push((pg, keep));
                }
            }
        }
        if parts.is_empty() && merge.is_empty() {
            return;
        }
        let cur_snap = self.snap_of.get(&self.queue).copied();
        let mut g = SNAPS.lock();
        for k in [self.sub_snap, cur_snap.filter(|c| Some(*c) != self.sub_snap)].into_iter().flatten() {
            if let Some(s) = g.get_mut(&k) {
                if s.done || s.taking {
                    continue;
                }
                for &sp in &parts {
                    if s.own_seen.insert(sp) {
                        s.own_spans.push(sp);
                    }
                }
            }
        }
        if let Some(s) = self.sub_snap.and_then(|k| g.get_mut(&k)) {
            if !s.done && !s.taking {
                for (pg, keep) in merge {
                    if s.own_merge_seen.insert(pg) {
                        s.own_merge.push((pg, keep));
                    }
                }
            }
        }
    }

    fn own_cpu_read(&mut self, first: u64, end: u64) {
        let mut parts: Vec<(u64, u64)> = Vec::new();
        let mut cur = first;
        for (g0, g1) in self.rule.own.gaps(first, end) {
            if g0 > cur {
                parts.push((cur, g0));
            }
            cur = g1;
        }
        if cur < end {
            parts.push((cur, end));
        }
        let (Some(&(lo, _)), Some(&(_, hi))) = (parts.first(), parts.last()) else { return };
        let t0 = Instant::now();
        let mut dirty: Vec<u64> = Vec::new();
        if !super::ww::peek(lo, hi, &mut dirty) {
            self.stats.own_looks_missed += 1;
            dirty.clear();
            for &(a, b) in &parts {
                let _ = super::ww::dirty(a, b, &mut dirty);
            }
        }
        for &p in &dirty {
            if self.rule.own.contains(p) && !self.rule.own_now.contains(p) {
                self.rule.own.remove(p, p + 1);
                self.rule.hashes.remove(&p);
                self.stats.own_cpu += 1;
            }
        }
        self.stats.ns_own_cpu += t0.elapsed().as_nanos() as u64;
    }

    /// A load a program reads on the GPU (`Sources::gpu`): its pages taken into the mirror before
    /// the command, by the takes at execution or, without them, by the walk's uploads as a
    /// resource's range. Outside the takes' window the GPU reads zeros for it: counted, the first
    /// logged.
    fn take_gpu_load(&mut self, a: u64, n: u32, ups: &mut Vec<u64>) {
        if n == 0 {
            return;
        }
        let a = a & !3;
        if !exec_takes() || in_window(a, 4 * n as u64) {
            self.take(a, 4 * n as u64, false, 0, ups);
        } else {
            self.stats.gpu_loads_outside += 1;
            if self.stats.gpu_loads_outside == 1 {
                crate::warn!("native exec: a load read on the GPU outside the takes' window: {a:#x}+{} dwords (it reads zeros)", n);
            }
        }
    }

    /// `merged_takes`: the stretch's take ranges as one take at the stretch's start, stamped now (the
    /// stretch's commands are all walked: the title's writes for them are done).
    fn flush_takes(&mut self) {
        if !self.stretch_takes.is_empty() {
            let mut t = std::mem::take(&mut self.stretch_takes);
            // (Sorted and joined here, on the walk's thread: in the executor's take they were ~2.4%
            // of its thread in heavy views, run -032744.)
            if t.len() > 1 {
                t.sort_unstable();
                let mut j = 0;
                for i in 1..t.len() {
                    if t[i].0 <= t[j].1 {
                        t[j].1 = t[j].1.max(t[i].1);
                    } else {
                        j += 1;
                        t[j] = t[i];
                    }
                }
                t.truncate(j + 1);
            }
            let at = self.stretch_start.min(self.ops.len());
            let stamp = if take_stamp_sub() { self.take_stamp } else { LOOK_CLOCK.load(Ordering::SeqCst) };
            if look_thread_on() {
                look_ahead(&t, stamp);
            }
            self.ops.insert(at, Op::Take(t, stamp));
        }
        self.stretch_start = self.ops.len();
        self.take_gen = self.take_gen.wrapping_add(1).max(1);
    }

    /// The look clock at the title's hand-over of the submission being walked (`shadow::CUR_H`).
    pub fn set_load_h(&mut self, h: u64) {
        self.load_h = h;
    }

    /// The submission ends: its ops go to the executor.
    pub fn end(&mut self) {
        self.flush_takes();
        self.stretch_start = 0;
        if self.dead || self.ops.is_empty() {
            self.ops.clear();
            return;
        }
        self.ops.push(Op::End);
        if alone() {
            *ALONE_WALKED.lock().entry(self.queue).or_insert(0) += 1;
        }
        self.ops_hint.insert(self.queue, self.ops.len());
        let sub = Sub { queue: self.queue, ops: std::mem::take(&mut self.ops), upload_bytes: self.upload_bytes };
        self.stats.subs += 1;
        if self.exact && hold_frame() && !continuous() {
            self.held.push(sub);
            return;
        }
        let ts = Instant::now();
        self.send_sub(sub);
        self.stats.ns_send += ts.elapsed().as_nanos() as u64;
    }

    /// `stream_ops`: a large submission's ops sent to the executor while the walk is still on it,
    /// once that many are listed (the stretch so far closed with its take first). The executor
    /// numbers ops as they arrive and the walk is on one submission at a time, so the order holds;
    /// the submission's end comes with its last part.
    pub fn stream(&mut self) {
        let n = stream_ops();
        if n == 0 || self.dead || self.ops.len() < n || (self.exact && hold_frame() && !continuous()) {
            return;
        }
        self.flush_takes();
        self.ops_hint.insert(self.queue, self.ops.len());
        let sub = Sub { queue: self.queue, ops: std::mem::take(&mut self.ops), upload_bytes: std::mem::take(&mut self.upload_bytes) };
        self.stretch_start = 0;
        self.stats.streamed += 1;
        let ts = Instant::now();
        self.send_sub(sub);
        self.stats.ns_send += ts.elapsed().as_nanos() as u64;
    }

    fn send_sub(&mut self, sub: Sub) {
        // (The executor's queued uploads bounded: the title waits for it.)
        let t0 = Instant::now();
        while QUEUED_BYTES.load(Ordering::Relaxed) > queued_max() && t0.elapsed() < give_up_after() && !EXEC_STOP.load(Ordering::Relaxed) && !EXEC_STARVED.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_micros(500));
        }
        QUEUED_BYTES.fetch_add(sub.upload_bytes, Ordering::Relaxed);
        let bytes = sub.upload_bytes;
        if !self.send(Msg::Sub(sub)) {
            QUEUED_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    fn send(&mut self, m: Msg) -> bool {
        if EXEC_STOP.load(Ordering::Relaxed) {
            self.dead = true;
            return false;
        }
        let t0 = Instant::now();
        let mut m = m;
        loop {
            match self.tx.try_send(m) {
                Ok(()) => return true,
                Err(TrySendError::Full(back)) => {
                    // (Behind after a missed reply: dropped at once, the title not slowed.)
                    if t0.elapsed() > give_up_after() || self.pending.is_some() || EXEC_STOP.load(Ordering::Relaxed) {
                        self.stats.dropped += 1;
                        if self.stats.dropped == 1 {
                            crate::warn!("native exec: the executor is behind by 4096 submissions: a submission dropped (its results diverge from here)");
                        }
                        return false;
                    }
                    m = back;
                    std::thread::sleep(Duration::from_micros(500));
                }
                Err(TrySendError::Disconnected(_)) => {
                    if !self.dead {
                        crate::error!("native exec: the executor thread ended: off");
                    }
                    self.dead = true;
                    return false;
                }
            }
        }
    }

    /// The memory rule for one range a command names: `ups` gets the pages
    /// to upload now.
    /// Outside the compared frame a page of the engine's other allocators
    /// that the mirror holds a copy of is not hashed again (static data:
    /// the compared frame, right after a sync, hashes every page it names,
    /// and the mirror's copy is that of its last upload either way).
    fn take(&mut self, base: u64, size: u64, write: bool, writer: u64, ups: &mut Vec<u64>) {
        // (`exec_takes`: the window's pages listed for the executor's take; written ranges noted.)
        if exec_takes() && size > 0 && in_window(base, size.min(RANGE_CAP)) {
            let size = size.min(RANGE_CAP);
            let (first, end) = (base >> 12, ((base + size - 1) >> 12) + 1);
            if write {
                self.rule.written.add(first, end);
                self.rule.written_bytes.add(base, base + size);
                self.rule.log.push((first, end, writer));
            }
            // (`take_dedupe`: a range met already in this stretch is listed there, and its pages
            // stamped touched there: stamped at every meeting, ~66,000 ranges a flip, 91% of them
            // met again, the walk's thread took ~24% longer a flip with the trim on, run -201812.)
            let h = ((first ^ end.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
            if take_dedupe() && self.take_seen[h] == (first, end, self.take_gen) {
                self.stats.take_ranges_again += 1;
            } else {
                self.take_seen[h] = (first, end, self.take_gen);
                self.take_pages.push((first, end));
                mark_touch(first << 12, end << 12);
            }
            self.stats.take_ranges += 1;
            return;
        }
        let key = (base, size);
        // (Every frame drawn: a read range's static pages kept only while a sample of its bytes
        // stays the same. Kept until the next compared frame, the intro movie's frames, which
        // the CPU writes into the engine's other allocators, reached the executor at the checks
        // only: its pictures between them showed a flat grey.)
        let mut force = hash_all() && !write;
        let by_ww = !self.exact && !write && ww_wanted() && super::ww::on();
        if continuous() && !self.exact && !write && !force && !by_ww {
            let sample = sample_hash(base, size.min(RANGE_CAP));
            if self.rule.samples.insert(key, sample) != Some(sample) {
                force = true;
                self.stats.sample_walks += 1;
            }
        }
        if !self.exact && !force && !write && !by_ww && self.rule.memo.contains(&key) {
            self.stats.kept_ranges += 1;
            return;
        }
        let cap = if self.exact { EXACT_CAP } else { RANGE_CAP };
        let size = if size > cap {
            self.stats.capped += 1;
            cap
        } else {
            size
        };
        if size == 0 || base >= SPAN_END || base + size <= SPAN_BASE {
            return;
        }
        let (first, end) = (base.max(SPAN_BASE) >> 12, ((base + size - 1).min(SPAN_END - 1) >> 12) + 1);
        mark_touch(first << 12, end << 12);
        let whole = readable(first << 12, (end - first) << 12);
        let exact = self.exact;
        // (Static pages kept as they are: outside the compared frame, unless the range's sample
        // changed.)
        let keep_static = !exact && !force;
        let mut unreadable = 0u64;
        if write {
            // Written: the pages its own from here (each new one made current first).
            self.rule.written.add(first, end);
            self.rule.written_bytes.add(base.max(SPAN_BASE), (base + size).min(SPAN_END));
            self.rule.log.push((first, end, writer));
            if own_ww() {
                // (Pages already the executor's own from an earlier frame that the CPU wrote
                // since: taken by the submission's start snapshot before its work writes them
                // again. The marks dropped here were the only sign of those writes: a page holding
                // a counter the light clusters' program bumps every frame and values the CPU writes
                // for the HUD kept the HUD's values of the frame after a sync, the loading screen's
                // clouds vanished a few frames after each sync, runs -222421, -222914.)
                if !exact && sub_snaps() && self.sub_snap.is_some() && super::ww::on() && self.rule.own.overlaps(first, end) {
                    self.own_writes_to_snap(first, end);
                }
                self.rule.own_now.add(first, end);
                self.own_now_ver += 1;
                note_exec_write(first, end);
                self.rule.own_now_bytes.add(base.max(SPAN_BASE), (base + size).min(SPAN_END));
                // (`DS_NATIVE_EXEC_WATCH_WRITE=<hex address>`, diagnosis: the executor's writes
                // whose range covers that address, the writer and the range, at most 200 lines.)
                if let Some(w) = watch_write() {
                    if base <= w && w < base + size && self.stats.watch_writes < 200 {
                        self.stats.watch_writes += 1;
                        crate::info!("native exec: watched write at walk flip {}: [{base:#x}, +{size:#x}) by {writer:016x} covers {w:#x}", self.flips);
                    }
                }
                super::ww::forget(first, end);
            }
            for (g0, g1) in self.rule.own.gaps(first, end) {
                for (h0, h1) in self.rule.checked.gaps(g0, g1) {
                    for p in h0..h1 {
                        self.stats.walked_w += 1;
                        let a = p << 12;
                        if whole || readable(a, PAGE) {
                            let h = page_hash(a);
                            self.stats.hashed += PAGE;
                            if self.rule.hashes.get(&p) != Some(&h) {
                                ups.push(p);
                            }
                        } else {
                            self.stats.unreadable += 1;
                            unreadable += 1;
                        }
                    }
                }
                self.rule.checked.add(g0, g1);
                // (`DS_NATIVE_ALONE_NO_OWN=1`: written pages stay the CPU's, hashed and uploaded
                // at their next read as any other, guest memory holding the GPU's stores too.)
                if !no_own() {
                    for p in g0..g1 {
                        if self.rule.hashes.remove(&p).is_none() {
                            self.rule.note_known(p);
                        }
                    }
                    self.rule.own.add(g0, g1);
                }
            }
            self.last_unreadable = unreadable;
            return;
        }
        // Read: the pages it does not own; outside the compared frame the pages of the
        // engine's other allocators that are hashed already are left as they are (a bit
        // per page, a map of them per MiB).
        let mut all_kept = keep_static;
        if own_ww() && !exact && ww_wanted() && super::ww::on() && self.rule.own.overlaps(first, end) {
            if sub_snaps() && self.sub_snap.is_some() {
                let t = Instant::now();
                self.own_to_snaps(first, end);
                WALK_OWN_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            } else {
                let t = Instant::now();
                self.own_cpu_read(first, end);
                WALK_OWN_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        let t_spans = Instant::now();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (o0, o1) in self.rule.own.gaps(first, end) {
            spans.extend(self.rule.checked.gaps(o0, o1));
        }
        WALK_SPANS_NS.fetch_add(t_spans.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // (Every frame drawn, outside the compared frame: large spans by the write watch, the
        // pages written since the walk last looked and those never hashed. ~182 MiB a flip was
        // hashed at the main menu, of which the write watch marked ~3% written.)
        if !exact && ww_wanted() && super::ww::on() {
            let mut todo: Vec<u64> = Vec::new();
            let mut rest: Vec<(u64, u64)> = Vec::new();
            let mut dirty: Vec<u64> = Vec::new();
            for &(g0, g1) in &spans {
                if g1 - g0 < WW_MIN_PAGES {
                    rest.push((g0, g1));
                    continue;
                }
                dirty.clear();
                let tw = Instant::now();
                let looked = super::ww::dirty(g0, g1, &mut dirty);
                WALK_WW_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                WALK_WW_N.fetch_add(1, Ordering::Relaxed);
                if !looked {
                    self.stats.ww_fallbacks += 1;
                    rest.push((g0, g1));
                    continue;
                }
                self.stats.ww_looks += 1;
                let t_scan = Instant::now();
                let mut d = dirty.iter().peekable();
                for p in g0..g1 {
                    let written = d.next_if(|&&x| x == p).is_some();
                    if written || !self.rule.hashes.contains_key(&p) {
                        self.stats.walked_r += 1;
                        if whole || readable(p << 12, PAGE) {
                            todo.push(p);
                            if written {
                                self.stats.ww_written += 1;
                                WALK_HASH_MARKED.fetch_add(1, Ordering::Relaxed);
                                if FLIPLOG_ON.load(Ordering::Relaxed) {
                                    *WALK_MARKED_OWNERS.lock().get_or_insert_with(HashMap::new).entry(crate::engine::owner(p << 12)).or_insert(0) += 1;
                                }
                            }
                        } else {
                            self.stats.unreadable += 1;
                            unreadable += 1;
                            self.rule.set_hash(p, 0);
                        }
                    } else {
                        self.stats.ww_unchanged += 1;
                    }
                }
                WALK_SCAN_NS.fetch_add(t_scan.elapsed().as_nanos() as u64, Ordering::Relaxed);
                WALK_SCAN_PAGES.fetch_add(g1 - g0, Ordering::Relaxed);
                self.rule.checked.add(g0, g1);
            }
            // (Small spans: every page hashed.)
            for (g0, g1) in rest {
                for p in g0..g1 {
                    self.stats.walked_r += 1;
                    if whole || readable(p << 12, PAGE) {
                        todo.push(p);
                        WALK_HASH_SMALL.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.stats.unreadable += 1;
                        unreadable += 1;
                        self.rule.set_hash(p, 0);
                    }
                }
                self.rule.checked.add(g0, g1);
            }
            let th = Instant::now();
            let hashes = hash_pages(&todo);
            WALK_HASH_NS.fetch_add(th.elapsed().as_nanos() as u64, Ordering::Relaxed);
            WALK_HASH_PAGES.fetch_add(todo.len() as u64, Ordering::Relaxed);
            self.stats.hashed += PAGE * todo.len() as u64;
            let t_judge = Instant::now();
            for (&p, &h) in todo.iter().zip(&hashes) {
                if self.rule.hashes.get(&p) != Some(&h) {
                    ups.push(p);
                    self.rule.set_hash(p, h);
                }
            }
            WALK_JUDGE_NS.fetch_add(t_judge.elapsed().as_nanos() as u64, Ordering::Relaxed);
            self.last_unreadable = unreadable;
            return;
        }
        // (The pages to hash collected first, hashed together, on several threads when many,
        // then judged in order: hashing was ~24 ms a flip of the title's walk at the main menu,
        // ~190 MiB a flip.)
        let mut todo: Vec<u64> = Vec::new();
        for (g0, g1) in spans {
            let mut p = g0;
            let mut mib = u64::MAX;
            let mut framed = true;
            let mut bits = [0u64; 4];
            while p < g1 {
                if p >> 8 != mib {
                    mib = p >> 8;
                    let o = crate::engine::owner(p << 12);
                    framed = o == 0 || self.frame_ids.contains(&o);
                    bits = self.rule.known.get(&mib).copied().unwrap_or([0; 4]);
                    if keep_static && !framed && bits == [u64::MAX; 4] {
                        let stop = ((mib + 1) << 8).min(g1);
                        self.stats.kept += stop - p;
                        p = stop;
                        continue;
                    }
                }
                if keep_static && !framed && bits[((p >> 6) & 3) as usize] >> (p & 63) & 1 != 0 {
                    self.stats.kept += 1;
                    p += 1;
                    continue;
                }
                self.stats.walked_r += 1;
                all_kept = false;
                let a = p << 12;
                if whole || readable(a, PAGE) {
                    todo.push(p);
                    // (Diagnosis: why it is hashed.)
                    if framed {
                        self.stats.hashed_framed += 1;
                    } else if force {
                        self.stats.hashed_forced += 1;
                    } else {
                        self.stats.hashed_other += 1;
                    }
                } else {
                    self.stats.unreadable += 1;
                    unreadable += 1;
                    // (0: unreadable; a later readable hash differs and uploads it.)
                    self.rule.set_hash(p, 0);
                }
                p += 1;
            }
            self.rule.checked.add(g0, g1);
            if exact {
                self.frame_read.add(g0, g1);
            }
        }
        // (Diagnosis: of the pages hashed in large ranges, how many the guest write watch marks
        // written now, a query that resets nothing: whether main's takes reset them.)
        if todo.len() >= 1024 && self.stats.ww_probes < 4000 {
            self.stats.ww_probes += 1;
            let (lo, hi) = (todo[0] << 12, (todo[todo.len() - 1] + 1) << 12);
            let mut w = Vec::new();
            if crate::mem::written_pages(lo, hi, &mut w).is_some() {
                let set: HashSet<u64> = w.iter().map(|a| a >> 12).collect();
                self.stats.ww_marked += todo.iter().filter(|p| set.contains(p)).count() as u64;
                self.stats.ww_seen += todo.len() as u64;
            } else {
                self.stats.ww_untold += 1;
            }
        }
        let th = Instant::now();
        let hashes = hash_pages(&todo);
        WALK_HASH_NS.fetch_add(th.elapsed().as_nanos() as u64, Ordering::Relaxed);
        WALK_HASH_PAGES.fetch_add(todo.len() as u64, Ordering::Relaxed);
        self.stats.hashed += PAGE * todo.len() as u64;
        if todo.len() >= 64 {
            let e = self.stats.hashed_by.entry((base, size)).or_insert((0, 0));
            e.0 += PAGE * todo.len() as u64;
            e.1 += 1;
        }
        for (&p, &h) in todo.iter().zip(&hashes) {
            if self.rule.hashes.get(&p) != Some(&h) {
                ups.push(p);
                self.rule.set_hash(p, h);
            }
        }
        if all_kept {
            self.rule.memo.insert(key);
        }
        self.last_unreadable = unreadable;
    }

    /// The pages in `ups` copied from guest memory into an upload op (runs
    /// of consecutive pages together).
    fn upload(&mut self, mut ups: Vec<u64>) {
        if !self.take_pages.is_empty() {
            if merged_takes() {
                self.stretch_takes.append(&mut self.take_pages);
            } else {
                // (The next command's list with room for its ranges: grown a push at a time it was
                // ~3% of the walk, run -003633.)
                let t = std::mem::replace(&mut self.take_pages, Vec::with_capacity(8));
                self.ops.push(Op::Take(t, LOOK_CLOCK.load(Ordering::SeqCst)));
                self.take_gen = self.take_gen.wrapping_add(1).max(1);
            }
        }
        if ups.is_empty() {
            return;
        }
        ups.sort_unstable();
        ups.dedup();
        let mut items: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut k = 0;
        while k < ups.len() {
            let mut e = k + 1;
            while e < ups.len() && ups[e] == ups[e - 1] + 1 && e - k < 2048 {
                e += 1;
            }
            let (a, n) = (ups[k] << 12, ((e - k) as u64) << 12);
            if readable(a, n) {
                let mut v = vec![0u8; n as usize];
                unsafe { std::ptr::copy_nonoverlapping(a as *const u8, v.as_mut_ptr(), n as usize) };
                items.push((a, v));
            } else {
                for p in &ups[k..e] {
                    let a = p << 12;
                    if readable(a, PAGE) {
                        let mut v = vec![0u8; PAGE as usize];
                        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, v.as_mut_ptr(), PAGE as usize) };
                        items.push((a, v));
                    }
                }
            }
            k = e;
        }
        // (A page not its own hashed as copied: the walk hashed it a moment before, and a write
        // between the two left the rule naming bytes the mirror did not get.)
        for (a, v) in &items {
            self.rule.hash_copied(*a, v);
        }
        let bytes: u64 = items.iter().map(|i| i.1.len() as u64).sum();
        self.stats.upload_pages += bytes / PAGE;
        self.stats.upload_bytes += bytes;
        self.upload_bytes += bytes;
        self.ops.push(Op::Upload(items));
    }

    /// A record's load words whose memory the executor's own work writes
    /// (every page of it own when the walk meets the command): those come
    /// from the mirror on the GPU before the command (`Exec::rec_loads`).
    /// Whether a run's member (`shadow::item_runs`) takes `dispatch_member`: the op before it is a
    /// dispatch of its run with the same group, waves and no condition, both small and direct, and
    /// nothing tainted, exact, traced, watched or censused here.
    #[allow(clippy::too_many_arguments)]
    fn member_walk_ok(&self, pre: &super::shadow::PreRec, prog: &Prog, local: [u32; 3], rsrc2: u32, initiator: u32, groups: Groups) -> bool {
        let small = matches!(groups, Groups::Direct(g) if g[1] == 1 && g[2] == 1 && g[0] >= 1 && g[0] <= ::native::exec::RUN_SMALL);
        let wave64 = initiator & (1 << 15) == 0;
        small
            && self.cond.is_none()
            && !self.exact
            && exec_takes()
            && self.rule.tainted.is_empty()
            && self.rule.tainted_bases.is_empty()
            && prog.hash != FILL_KERNEL
            && !super::images::traced(prog.hash)
            && !watch_on(self.flips)
            && group_census() == 0
            && gpu_loads_check() == 0
            && matches!(self.ops.last(), Some(Op::Dispatch(d)) if d.rec.pre.run == pre.run && d.prog.hash == prog.hash && d.local == local && d.rsrc2 == rsrc2 && d.wave64 == wave64 && d.cond.is_none() && matches!(d.groups, Groups::Direct(_)))
    }

    /// A run's member (`shadow::item_runs`) right after its run's dispatch: the pages of what it
    /// reads apart from its run's first taken (its own buffers, its loads read apart and those read
    /// on the GPU), its load words in the executor's own pages listed, and its op. Its run's other
    /// buffers, their written ranges and their clears and fills are its first's; a written buffer of
    /// its own (`shadow::item_runs_written`) is taken as written, its write-backs, clears and fills
    /// noted as the full path notes a dispatch's.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_member(&mut self, local: [u32; 3], rsrc2: u32, prog: &'static Prog, w: &'static Writer<'static>, pre: std::sync::Arc<super::shadow::PreRec>, groups: Groups, initiator: u32) {
        let t = Tick::now();
        let mut ups = Vec::new();
        let mut wranges: Vec<(u64, u64)> = Vec::new();
        if let Some(m) = pre.member.as_deref() {
            for &(r, base, size) in &pre.srcs.ranges {
                if m.res.contains(&(r as u32)) {
                    let write = prog.plan.resources.get(r).is_some_and(|x| x.written);
                    self.take(base, size, write, prog.hash, &mut ups);
                    if write {
                        wranges.push((base, size));
                    }
                }
            }
            for &(_, a, n) in &m.loads {
                if n > 0 && in_window(a & !3, 4 * n as u64) {
                    self.take(a & !3, 4 * n as u64, false, 0, &mut ups);
                }
            }
            for &(a, n) in &m.gpu {
                self.take_gpu_load(a, n, &mut ups);
            }
        }
        self.upload(ups);
        let own_loads = self.own_loads(&pre.srcs);
        if prog_census() {
            prog_census_note(0, prog.hash, 0, true, false, false);
        }
        let wb = if alone() && !wranges.is_empty() { alone_wb(&wranges, self.queue) } else { Vec::new() };
        self.ops.push(Op::Dispatch(Box::new(Disp { prog, w, wave64: initiator & (1 << 15) == 0, local, rsrc2, rec: RecRef::new(pre), groups, cond: None, own_loads, snap: None, loads_done: false, note: None, wb, h: self.load_h, gpu: Vec::new() })));
        self.stats.dispatches += 1;
        ITEM_RUNS_X[0].fetch_add(1, Ordering::Relaxed);
        if !wranges.is_empty() {
            ITEM_RUNS_WRITTEN.fetch_add(1, Ordering::Relaxed);
        }
        for (b, n) in wranges {
            self.fast_clears(b, b + n, None, prog.hash);
            self.image_fills(b, n, None, prog.hash);
        }
        self.stats.ns += t.elapsed().as_nanos() as u64;
    }

    fn own_loads(&self, srcs: &::native::record::Sources) -> Vec<(u32, u64, u32)> {
        if self.rule.own.is_empty() || !own_loads_on() || srcs.loads.is_empty() {
            return Vec::new();
        }
        // (One look over the span of all its loads first: in alone mode the own pages lie outside
        // the window the loads mostly come from, and a lookup a load was still ~7% of the walk in
        // heavy views, run -014009.)
        let lo = srcs.loads.iter().map(|&(_, a, _)| a >> 12).min().unwrap_or(0);
        let hi = srcs.loads.iter().map(|&(_, a, n)| ((a + 4 * n.max(1) as u64 - 1) >> 12) + 1).max().unwrap_or(0);
        if !self.rule.own.overlaps(lo, hi) {
            return Vec::new();
        }
        let own: Vec<(u32, u64, u32)> = srcs
            .loads
            .iter()
            .copied()
            .filter(|&(_, a, n)| {
                let (p0, p1) = (a >> 12, ((a + 4 * n.max(1) as u64 - 1) >> 12) + 1);
                // (~15% of the walk in heavy views with a list of gaps made for every load of both
                // stages of every draw, run -005705.)
                in_span(a, 4 * n as u64) && self.rule.own.covers(p0, p1)
            })
            .collect();
        if !own_ww() {
            return own;
        }
        // (Every frame drawn: of those, only the words this frame's work wrote. The CPU's words in
        // a page the executor's work wrote in an earlier frame are the walk's, or a snapshot's:
        // the mirror's copy of them can be another frame's data. The wind field's per-dispatch
        // table sat in such a page at the arrival, its source count read 0x5204 from the mirror
        // instead of 0, the program summed ~21,000 sources of garbage and wrote NaN, which the
        // volumetric fog's history kept and spread, run -021533.)
        // (Nor the words of the T#s its image handles are bound from: the binding is the walk's,
        // or a snapshot's (`Run::redo_tsharps`), and the module reads the words it was bound by
        // (a 3D-or-2D handle picks its view by the T#'s type). At the arrival the wind field's
        // global wind texture's T# came from the mirror (the level's 128^3 volume, type 3D) while
        // its binding was the walk's 4x4 placeholder: the module took the 3D view, a dummy, and
        // wrote NaN, run -021947.)
        let tsharps: Vec<u64> = srcs.images.iter().map(|&(_, a, _)| a).collect();
        let mut out = Vec::new();
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for (at, a, n) in own {
            written_word_runs(&self.rule.own_now_bytes, a, n, &tsharps, &mut runs);
            for &(k0, len) in &runs {
                out.push((at + k0, a + 4 * k0 as u64, len));
            }
        }
        out
    }

    /// A compute dispatch the shadow recorded (`rec`: guest addresses).
    #[allow(clippy::too_many_arguments)]
    /// Whether the executor runs this frame's work (`continuous`).
    fn active(&self) -> bool {
        // (Every frame from the first sync on: walked from the boot, the executor built a backlog
        // of ~2.1 M ops that the first sync dropped. Not while it sits out frames for memory.)
        self.exact || (continuous() && (alone() || self.flips >= check_from()) && !self.paused)
    }

    pub(super) fn dispatch(&mut self, local: [u32; 3], rsrc2: u32, prog: &'static Prog, w: &'static Writer<'static>, pre: std::sync::Arc<super::shadow::PreRec>, groups: Groups, initiator: u32) {
        if !self.active() {
            return;
        }
        let groups = if initiator & (1 << 5) != 0 { thread_groups(prog.hash, groups, local, initiator) } else { groups };
        // (A run's member right after its run's dispatch: only what is its own, `dispatch_member`.)
        let tm = Tick::now();
        if pre.member.is_some() && self.member_walk_ok(&pre, prog, local, rsrc2, initiator, groups) {
            self.dispatch_member(local, rsrc2, prog, w, pre, groups, initiator);
            member_cost(1 + 1, tm);
            return;
        }
        self.dispatch_whole(local, rsrc2, prog, w, pre, groups, initiator);
        member_cost(3, tm);
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_whole(&mut self, local: [u32; 3], rsrc2: u32, prog: &'static Prog, w: &'static Writer<'static>, pre: std::sync::Arc<super::shadow::PreRec>, groups: Groups, initiator: u32) {
        let out = &pre.outcome;
        let srcs = &pre.srcs;
        let (rec, user) = (&pre.rec, &pre.user);
        let t = Tick::now();
        let why = if !images_on() && (!prog.layout.handles.is_empty() || prog.plan.resources.iter().any(|r| !matches!(r.kind, rdna::analysis::ResKind::Buffer | rdna::analysis::ResKind::Global))) {
            Some("images, samplers or tables")
        } else if !prog.plan.errors.is_empty() {
            Some("plan errors")
        } else if out.unresolved > 0 {
            Some("unresolved words")
        } else if out.unread > 0 {
            Some("unread words")
        } else if out.unplaced > 0 {
            Some("buffers outside the span")
        } else if matches!(groups, Groups::Indirect(a) if !self.rule.tainted.is_empty() && self.rule.tainted.contains(a >> 12)) {
            // (Its group count written by left-out work is not the console's: left out, as
            // such draws are; it ran before, with whatever count the executor's memory held.)
            Some("indirect arguments from left-out work")
        } else {
            None
        };
        let t_r = Tick::now();
        let ranges: &[(usize, u64, u64)] = &srcs.ranges;
        self.stats.ns_ranges += t_r.elapsed().as_nanos() as u64;
        if let Some(why) = why {
            *self.stats.skipped.entry(why).or_insert(0) += 1;
            // (Every frame drawn: each left-out program's first time, with why: the roots of what
            // the picture lacks and of the taint.)
            if continuous() && self.stats.left_out_logged.len() < 96 && self.stats.left_out_logged.insert((prog.hash, 0, why)) {
                let detail = match why {
                    "buffers outside the span" => {
                        let outside: Vec<String> = ranges.iter().filter(|&&(_, b, n)| !in_span(b, n.max(1))).map(|(r, b, n)| format!("r{r} {b:#x}+{n:#x}")).collect();
                        format!("the ranges outside {SPAN_BASE:#x}..{SPAN_END:#x}: {}", outside.join(", "))
                    }
                    "unresolved words" | "unread words" => format!("{} unresolved, {} unread", out.unresolved, out.unread),
                    "plan errors" => format!("{:?}", prog.plan.errors.iter().take(3).collect::<Vec<_>>()),
                    _ => match groups {
                        Groups::Indirect(a) => format!("its arguments at {a:#x}"),
                        Groups::Direct(g) => format!("groups {g:?}"),
                    },
                };
                crate::info!("native exec: left out at walk flip {}: dispatch {:016x} ({why}): {detail}", self.flips, prog.hash);
            }
            if why == "images, samplers or tables" {
                *self.image_census.entry(self.cmd_owners.clone()).or_insert(0) += 1;
            }
            // (A traced program left out for its buffers: the ranges outside the span.)
            if why == "buffers outside the span" && super::images::traced(prog.hash) && self.stats.span_reports < 8 {
                self.stats.span_reports += 1;
                let outside: Vec<String> = ranges.iter().filter(|&&(_, b, n)| !in_span(b, n.max(1))).map(|(r, b, n)| format!("r{r} {b:#x}+{n:#x}")).collect();
                crate::info!("native exec: trace {:016x} left out for its buffers: {} (the span {SPAN_BASE:#x}..{SPAN_END:#x})", prog.hash, if outside.is_empty() { "none of its ranges outside (a pointer's assumed extent past the end?)".to_string() } else { outside.join(", ") });
            }
            let origin = self.root(format!("left-out dispatches ({why}) of {:016x}", prog.hash));
            self.note_skipped(prog, ranges, origin);
            let (_, stored) = self.handle_bases(prog, rec);
            for b in stored {
                self.taint_base(b, origin);
            }
            return;
        }
        // (Work that reads what left-out work wrote this frame is tainted, and so is what it writes.)
        let page_span = |base: u64, size: u64| (base >> 12)..=((base + size.min(RANGE_CAP).max(1) - 1) >> 12);
        let args = match groups {
            Groups::Indirect(a) => Some(a >> 12),
            Groups::Direct(_) => None,
        };
        // (Read only for the taint and the watch: none while neither is on, `walk_lists`.)
        let (img_read, img_stored) = if walk_lists() && self.rule.tainted.is_empty() && self.rule.tainted_bases.is_empty() && !watch_on(self.flips) { (Vec::new(), Vec::new()) } else { self.handle_bases(prog, rec) };
        if watch_on(self.flips) {
            let rs: Vec<String> = img_read.iter().filter(|&&b| watched(b)).map(|b| format!("{b:#x}")).collect();
            let st: Vec<String> = img_stored.iter().filter(|&&b| watched(b)).map(|b| format!("{b:#x}")).collect();
            let wr: Vec<String> = ranges.iter().filter(|&&(r, b, n)| prog.plan.resources.get(r).is_some_and(|x| x.written) && watch_bases().iter().any(|&(s, l)| b < s + l && s < b + n.max(1))).map(|&(_, b, n)| format!("{b:#x}+{n:#x}")).collect();
            let rd: Vec<String> = ranges.iter().filter(|&&(r, b, n)| !prog.plan.resources.get(r).is_some_and(|x| x.written) && watch_bases().iter().any(|&(s, l)| b < s + l && s < b + n.max(1))).map(|&(_, b, n)| format!("{b:#x}+{n:#x}")).collect();
            if !rs.is_empty() || !st.is_empty() || !wr.is_empty() || !rd.is_empty() {
                crate::info!("native exec: watch at walk flip {}: dispatch {:016x} queue {:#x}: reads images [{}], stores images [{}], writes buffers [{}], reads buffers [{}]", self.flips, prog.hash, self.queue, rs.join(" "), st.join(" "), wr.join(" "), rd.join(" "));
            }
        }
        let tainted = (!self.rule.tainted.is_empty() && (args.is_some_and(|p| self.rule.tainted.contains(p)) || ranges.iter().any(|&(_, base, size)| {
            let r = page_span(base, size);
            self.rule.tainted.overlaps(*r.start(), *r.end() + 1)
        }))) || img_read.iter().chain(&img_stored).any(|b| self.rule.tainted_bases.contains(b));
        if tainted {
            let pages: Vec<(u64, u64)> = args.map(|p| (p, p + 1)).into_iter().chain(ranges.iter().map(|&(_, base, size)| {
                let r = page_span(base, size);
                (*r.start(), *r.end() + 1)
            })).collect();
            let bases: Vec<u64> = img_read.iter().chain(&img_stored).copied().collect();
            let origin = self.origin_of(&pages, &bases);
            self.note_taint(prog.hash, origin);
            for b in img_stored {
                self.taint_base(b, (false, prog.hash));
            }
        } else if continuous() && (!self.rule.tainted.is_empty() || !self.rule.tainted_bases.is_empty()) {
            // (Every frame drawn: what work run clean writes is the console's again. With no sync
            // to clear it, the taint of 12 dispatches left out at the gate's load stayed for good:
            // ~3,200 draws a frame left out for indirect arguments it covered, run -165209.)
            for &(r, base, size) in ranges {
                if prog.plan.resources.get(r).is_some_and(|x| x.written) && in_span(base, size) {
                    let p = page_span(base, size);
                    self.rule.tainted.remove(*p.start(), *p.end() + 1);
                }
            }
            for b in &img_stored {
                self.rule.tainted_bases.remove(b);
            }
        }
        // (Under a wait's snapshot: what it reads, copied when the label is set. The rule still
        // hashes those ranges: left to a pending snapshot alone, a snapshot not ready in time
        // left the executor stale data, a menu picture 14/255 off, NATIVE-TRIED.md 2026-11-28.)
        let t_s = Tick::now();
        let snap = match self.snap_of.get(&self.queue).copied().filter(|_| !exec_takes()) {
            None if exec_takes() => None,
            Some(k) => {
                let mut sr: Vec<(u64, u64)> = srcs.loads.iter().map(|&(_, a, n)| (a & !3, 4 * n as u64)).collect();
                for &(r, base, size) in ranges {
                    if !prog.plan.resources.get(r).is_some_and(|x| x.written) && size <= snap_range_max() {
                        sr.push((base, size));
                    }
                }
                // (The T#s' pages too: the title writes some after submitting, `Run::redo_tsharps`.)
                if continuous() {
                    for &(_, a, _) in &srcs.images {
                        sr.push((a & !3, 32));
                    }
                }
                self.snap_add(k, &sr);
                Some(k)
            }
            None => None,
        };
        self.stats.ns_snap += t_s.elapsed().as_nanos() as u64;
        let t_t = Tick::now();
        let mut ups = Vec::new();
        // (`DS_NATIVE_EXEC_TRACE=<hash>`: a traced program's ranges and their bytes now, again at
        // the release, and the last wait before it on its queue.)
        if self.exact && super::images::traced(prog.hash) {
            let last_wait = self.ops.iter().rev().find_map(|o| if let Op::Wait { addr, reference, .. } = o { Some((*addr, *reference)) } else { None });
            for &(r, base, size) in ranges {
                let write = prog.plan.resources.get(r).is_some_and(|x| x.written);
                let n = size.min(4096);
                let (h, head) = if readable(base, n) {
                    let v = unsafe { std::slice::from_raw_parts(base as *const u32, (n / 4) as usize) };
                    (fnv(v), v.iter().take(6).map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" "))
                } else {
                    (0, "unreadable".to_string())
                };
                // (A read range's first page: the programs that wrote it in the frame so far, in
                // walk order, 0 for the CP.)
                let p0 = base >> 12;
                let ws: Vec<String> = if write { Vec::new() } else { self.rule.log.iter().filter(|(f, e, _)| *f <= p0 && p0 < *e).map(|(_, _, w)| format!("{:08x}", w >> 32)).collect() };
                crate::info!("native exec: trace {:016x} #{}: r{r} {base:#x}+{size:#x} {} hash {h:016x} [{head}]; the last wait before it in this submission {:x?}; queue {:#x}; its page's writers in the frame: [{}]", prog.hash, self.traced_ranges.len(), if write { "written" } else { "read" }, last_wait, self.queue, ws.join(" "));
                if !write {
                    self.traced_ranges.push((prog.hash, base, n, h));
                }
            }
            // (Its group count: direct, or the indirect arguments as guest memory holds them
            // now and their page's writers in the frame so far, 0 for the CP.)
            let g = match groups {
                Groups::Direct(g) => format!("direct {g:?}"),
                Groups::Indirect(a) => {
                    let words = if readable(a & !3, 12) {
                        let v = unsafe { std::slice::from_raw_parts((a & !3) as *const u32, 3) };
                        format!("{:08x} {:08x} {:08x}", v[0], v[1], v[2])
                    } else {
                        "unreadable".to_string()
                    };
                    let p0 = a >> 12;
                    let ws: Vec<String> = self.rule.log.iter().filter(|(f, e, _)| *f <= p0 && p0 < *e).map(|(_, _, w)| format!("{:08x}", w >> 32)).collect();
                    format!("indirect at {a:#x}, guest memory now [{words}]; its page's writers in the frame: [{}]", ws.join(" "))
                }
            };
            crate::info!("native exec: trace {:016x} groups: {g}", prog.hash);
            // (With `DS_NATIVE_EXEC_TRACE_DEPTH`, in the first checked frame: each traced
            // dispatch's read ranges as the walk sees them, and a line a dispatch in copies.txt.)
            if trace_depth() != 0 && !self.dumps_done {
                if let Some(dir) = crate::run_dir() {
                    let dir = dir.join("draws");
                    let _ = std::fs::create_dir_all(&dir);
                    let k = self.stats.copy_dumps;
                    let mut line = format!("{k} {:016x}", prog.hash);
                    for &(r, base, size) in ranges {
                        let write = prog.plan.resources.get(r).is_some_and(|x| x.written);
                        line.push_str(&format!(" r{r} {base:#x}+{size:#x} {}", if write { "w" } else { "r" }));
                        if !write && size <= (64 << 10) && readable(base, size) {
                            let v = unsafe { std::slice::from_raw_parts(base as *const u8, size as usize) };
                            let _ = std::fs::write(dir.join(format!("copy-{k}-r{r}-{base:x}.bin")), v);
                        }
                    }
                    line.push('\n');
                    use std::io::Write as _;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("copies.txt")) {
                        let _ = f.write_all(line.as_bytes());
                    }
                    self.stats.copy_dumps += 1;
                }
            }
        }
        let first_here = self.exact && !self.rule.inputs.contains_key(&prog.hash);
        let mut ins: Vec<(u64, u64)> = Vec::new();
        let mut ins_unreadable = 0u64;
        for &(r, base, size) in ranges {
            let write = prog.plan.resources.get(r).is_some_and(|x| x.written);
            self.take(base, size, write, prog.hash, &mut ups);
            if first_here && !write && in_span(base, size) {
                ins.push((base, size.min(16 << 20)));
                ins_unreadable += self.last_unreadable;
            }
            if write && tainted && in_span(base, size) {
                let r = page_span(base, size);
                self.taint_range(*r.start(), *r.end() + 1, (false, prog.hash));
            }
        }
        if let Groups::Indirect(a) = groups {
            self.take(a, 12, false, 0, &mut ups);
            if first_here {
                ins.push((a & !3, 12));
            }
        }
        if first_here {
            self.rule.inputs.insert(prog.hash, (ins, ins_unreadable));
        }
        // (`exec_takes`: the pages its record's load words come from, taken with its ranges, so
        // that the mirror holds the CPU's words beside the GPU's when they are copied from it.)
        if exec_takes() {
            for &(_, a, n) in &srcs.loads {
                if n > 0 && in_window(a & !3, 4 * n as u64) {
                    self.take(a & !3, 4 * n as u64, false, 0, &mut ups);
                }
            }
        }
        // (The loads the program reads on the GPU, from the mirror: their pages taken alike.)
        for &(a, n) in &srcs.gpu {
            self.take_gpu_load(a, n, &mut ups);
        }
        self.stats.ns_take += t_t.elapsed().as_nanos() as u64;
        let t_u = Tick::now();
        self.upload(ups);
        self.stats.ns_upload += t_u.elapsed().as_nanos() as u64;
        let wranges: Vec<(u64, u64)> = ranges.iter().filter(|&&(r, _, _)| prog.plan.resources.get(r).is_some_and(|x| x.written)).map(|&(_, b, n)| (b, n)).collect();
        let wranges_note = wranges.clone();
        let t_o = Tick::now();
        let own_loads = self.own_loads(srcs);
        self.stats.ns_own += t_o.elapsed().as_nanos() as u64;
        // (The fill kernel, `FILL_KERNEL`: the element it stores at each index, its user data
        // s4-s7 packed by the V# in s0-s3, and the bytes its groups reach. Read before the user
        // words move into the op.)
        let fill = if prog.hash == FILL_KERNEL && user.len() >= 8 { fill_element(&user[..8]) } else { None };
        if prog.hash == FILL_KERNEL {
            fill_log(&user[..user.len().min(8)], fill.as_ref(), groups);
        }
        if group_census() > 0 {
            let mut mem: Vec<(u64, u64, bool)> = ranges.iter().map(|&(r, b, n)| (b, n, prog.plan.resources.get(r).is_some_and(|x| x.written))).collect();
            if let Groups::Indirect(a) = groups {
                mem.push((a, 12, false));
            }
            mem.extend(srcs.gpu.iter().map(|&(a, n)| (a, 4 * n as u64, false)));
            mem.extend(srcs.images.iter().filter_map(|&(_, t, k)| tsharp_base(t).map(|b| (b, 0, matches!(k, 1 | 2)))));
            gc_note(self.queue, "dispatch", prog.hash, &mem);
        }
        // (The record with its user words and sources into the op as it is, `RecRef`.)
        let gpu = if gpu_loads_check() > 0 { srcs.gpu.iter().map(|&(a, n)| (a, n, prog.hash)).collect() } else { Vec::new() };
        if prog_census() {
            let after = matches!(self.ops.last(), Some(Op::Dispatch(d)) if d.prog.hash == prog.hash);
            prog_census_note(0, prog.hash, 0, after, matches!(groups, Groups::Indirect(_)), false);
        }
        self.ops.push(Op::Dispatch(Box::new(Disp { prog, w, wave64: initiator & (1 << 15) == 0, local, rsrc2, rec: RecRef::new(pre), groups, cond: self.cond, own_loads, snap, loads_done: false, note: (self.exact && super::images::traced(prog.hash)).then(|| wranges_note.clone()), wb: if alone() { alone_wb(&wranges, self.queue) } else { Vec::new() }, h: self.load_h, gpu })));
        self.stats.dispatches += 1;
        let t_f = Tick::now();
        for (b, n) in wranges {
            self.fast_clears(b, b + n, None, prog.hash);
            match fill {
                Some(el) => {
                    // (Its groups' 64 threads store an element each: the bytes past them stay.)
                    let n = match groups {
                        Groups::Direct(g) if b == el.base && local[0] == 64 && local[1] == 1 && local[2] == 1 => n.min(g[0] as u64 * 64 * el.stride as u64),
                        _ => n,
                    };
                    let queued = n >= 4096 && self.image_bases.range(b..b.saturating_add(n)).next().is_some();
                    let t = trace_target().0;
                    if t != 0 && b <= t && t < b.saturating_add(n) && trace_target_on(self.flips) {
                        crate::info!("native exec: trace target at walk flip {}: the fill kernel stores [{b:#x}, +{n:#x}) over its base (an element of {} bytes, stride {}, {}): {}", self.flips, el.size, el.stride, if el.bytes[..el.size as usize].iter().all(|&x| x == 0) { "zeros" } else { "values" }, if queued { "a fill op queued" } else { "no fill op (no image base known in the range)" });
                    }
                    if queued {
                        self.ops.push(Op::ImageFill { base: b, len: n, value: None, writer: prog.hash, color: Some(el) });
                    }
                }
                None => self.image_fills(b, n, None, prog.hash),
            }
        }
        self.stats.ns_fill += t_f.elapsed().as_nanos() as u64;
        self.stats.ns += t.elapsed().as_nanos() as u64;
    }

    /// The writable ranges of work the executor leaves out (its pages are
    /// reported apart at the check), with the taint's origin.
    fn note_skipped(&mut self, prog: &Prog, ranges: &[(usize, u64, u64)], origin: (bool, u64)) {
        for &(r, base, size) in ranges {
            if !prog.plan.resources.get(r).is_some_and(|x| x.written) || !in_span(base, size) {
                continue;
            }
            let size = size.min(RANGE_CAP);
            self.taint_range(base >> 12, ((base + size.max(1) - 1) >> 12) + 1, origin);
        }
    }

    /// A root origin of taint: left-out work, by its label.
    fn root(&mut self, label: String) -> (bool, u64) {
        let n = self.rule.root_labels.len() as u32;
        let id = *self.rule.root_ids.entry(label.clone()).or_insert(n);
        if id == n {
            self.rule.root_labels.push(label);
        }
        (true, id as u64)
    }

    /// (Every frame drawn nothing is tainted: the executor's memory is its own work's every frame,
    /// and the indirect arguments' guard on its GPU zeroes counts past their limits
    /// (`Exec::guard_args`, every indirect dispatch and draw), so no work is left out for what
    /// left-out work wrote. The checks' taint, kept every frame drawn, left ~560 dispatches and
    /// ~1,000 draws a frame out for good after one draw left out at the walk's attacks: it
    /// tainted the page of ~40 dispatches' arguments between their writer and them every frame,
    /// the probe relight and the reflections among them; the dark pictures after attacks and
    /// deaths, runs -171519 and -175656. The left-out work itself is logged, `left out at walk
    /// flip`.)
    fn taint_range(&mut self, a: u64, b: u64, origin: (bool, u64)) {
        if continuous() {
            return;
        }
        self.rule.tainted.add(a, b);
        if taint_origins() && b > a && self.rule.origin_chunks.len() < 1 << 20 {
            for c in (a >> 4)..=((b - 1) >> 4) {
                self.rule.origin_chunks.entry(c).or_insert(origin);
            }
        }
    }

    fn taint_base(&mut self, base: u64, origin: (bool, u64)) {
        if continuous() {
            return;
        }
        self.rule.tainted_bases.insert(base);
        self.rule.origin_bases.entry(base).or_insert(origin);
    }

    /// The origin of the taint an input of these pages or image bases carries.
    fn origin_of(&self, pages: &[(u64, u64)], bases: &[u64]) -> Option<(bool, u64)> {
        for &(a, b) in pages {
            if taint_origins() && b > a {
                for c in (a >> 4)..=((b - 1) >> 4) {
                    if let Some(o) = self.rule.origin_chunks.get(&c) {
                        return Some(*o);
                    }
                }
            }
        }
        bases.iter().find_map(|b| self.rule.origin_bases.get(b).copied())
    }

    /// A program found tainted: its root (the left-out work at the chain's start).
    fn note_taint(&mut self, prog: u64, origin: Option<(bool, u64)>) {
        if self.rule.taint_root.contains_key(&prog) {
            return;
        }
        let root = match origin {
            Some((true, id)) => Some(id as u32),
            Some((false, p)) => self.rule.taint_root.get(&p).copied(),
            None => None,
        };
        let root = match root {
            Some(r) => r,
            None => self.root("unknown".to_string()).1 as u32,
        };
        self.rule.taint_root.insert(prog, root);
    }

    /// The roots of the tainted programs since the last hold, counted.
    fn taint_report(&self) -> String {
        let mut by: HashMap<u32, (u64, u64)> = HashMap::new();
        for (&p, &r) in &self.rule.taint_root {
            let e = by.entry(r).or_insert((0, p));
            e.0 += 1;
        }
        let mut v: Vec<(u32, (u64, u64))> = by.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        let parts: Vec<String> = v.iter().take(8).map(|(r, (n, ex))| format!("{} programs from {} (one: {ex:016x})", n, self.rule.root_labels.get(*r as usize).map_or("?", |s| s.as_str()))).collect();
        if parts.is_empty() { "none".to_string() } else { parts.join("; ") }
    }

    /// The owners of the images the command's record named (before `dispatch`).
    pub fn image_owners(&mut self, o: &[u8]) {
        self.cmd_owners.clear();
        self.cmd_owners.extend_from_slice(o);
        self.cmd_owners.sort_unstable();
        self.cmd_owners.dedup();
    }

    /// A draw begins (its stages come next).
    pub fn draw_begin(&mut self) {
        self.stages.clear();
    }

    /// A draw stage the walk recorded.
    #[allow(clippy::too_many_arguments)]
    /// A draw's stage: its record (`shadow::PreRec`), or with `err` why none was written.
    pub(super) fn stage(&mut self, kind: u8, prog: &'static Prog, w: &'static Writer<'static>, pre: std::sync::Arc<super::shadow::PreRec>, err: Option<&str>) {
        let out = if err.is_none() { Some(&pre.outcome) } else { None };
        let ok = out.is_some_and(|o| o.unresolved == 0 && o.unread == 0 && o.unplaced == 0) && prog.plan.errors.is_empty();
        let why = if ok {
            String::new()
        } else {
            match out {
                Some(o) => format!("{} unresolved, {} unread, {} unplaced, plan errors {:?}", o.unresolved, o.unread, o.unplaced, prog.plan.errors.iter().take(3).collect::<Vec<_>>()),
                None => format!("its record not written ({}), plan errors {:?}", err.unwrap_or("no error given"), prog.plan.errors.iter().take(3).collect::<Vec<_>>()),
            }
        };
        self.stages.push(Stage { kind, prog, w, pre, ok, why });
    }

    /// The draw's end: for the executor when the first slice takes it, else
    /// left out (its writes and targets taint what reads them).
    pub fn draw_end(&mut self, regs: &::native::pm4::Regs, ds: &::native::pm4::DrawState, cmd: &::native::pm4::Command) {
        self.draw_end_inner(Some((regs, ds, cmd)), None);
    }

    /// The draw's end with its plan made ahead by the records' pre-walk (`shadow::walk_list`): no
    /// registers here (the diagnoses that read them are left out).
    /// `batch_census`: this draw against the draw before it.
    fn batch_census_draw(&mut self, stages: &[Stage], vs: usize, ps: Option<usize>, plan: &super::draws::Plan) {
        let (vh, ph) = (stages[vs].prog.hash, ps.map_or(0, |i| stages[i].prog.hash));
        let mut cur = BcDraw { key: bc_key(vh, ph, plan), subs: self.stats.subs, ops_at: self.ops.len(), ..Default::default() };
        for (k, i) in [(0usize, Some(vs)), (1, ps)] {
            let Some(i) = i else { continue };
            let x = &stages[i];
            let src = x.sources();
            cur.user[k] = x.pre.user.clone();
            cur.rec[k] = x.pre.rec.clone();
            cur.images[k] = src.images.iter().map(|y| y.1).collect();
            cur.ranges[k] = src.ranges.iter().map(|y| (y.1, y.2)).collect();
            cur.loads[k] = src.loads.iter().map(|y| y.1).chain(src.gpu.iter().map(|y| y.0)).collect();
        }
        if let ::native::exec::DrawArgs::Indirect { args, stride, .. } = plan.args {
            cur.args = Some((args, stride));
        }
        // (In the same stretch: the same submission, and nothing but takes and uploads since.)
        let near = self.stats.bc_prev.as_ref().is_some_and(|p| {
            p.subs == cur.subs && p.ops_at < self.ops.len() && self.ops[p.ops_at + 1..].iter().all(|o| matches!(o, Op::Take(..) | Op::Upload(_)))
        });
        let st = &mut self.stats;
        st.bc[0] += 1;
        let same = near && st.bc_prev.as_ref().is_some_and(|p| p.key == cur.key);
        if same {
            let p = st.bc_prev.as_ref().unwrap();
            st.bc[1] += 1;
            st.bc_run += 1;
            let diff = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len());
            let du = diff(&cur.user[0], &p.user[0]) + diff(&cur.user[1], &p.user[1]);
            let dr = diff(&cur.rec[0], &p.rec[0]) + diff(&cur.rec[1], &p.rec[1]);
            let bucket = |n: usize| match n {
                0 => 0,
                1 => 1,
                2 => 2,
                3..=4 => 3,
                5..=8 => 4,
                _ => 5,
            };
            st.bc_user[bucket(du)] += 1;
            st.bc_rec[bucket(dr)] += 1;
            let images = cur.images == p.images;
            let ranges = cur.ranges == p.ranges;
            let loads = cur.loads == p.loads;
            st.bc[3] += images as u64;
            st.bc[4] += ranges as u64;
            st.bc[5] += loads as u64;
            st.bc[9] += (images && ranges && loads) as u64;
            // (The loads one delta on: every load's address the draw before's plus one constant.)
            let mut delta = !loads && cur.loads[0].len() == p.loads[0].len() && cur.loads[1].len() == p.loads[1].len();
            let mut d: Option<i64> = None;
            for k in 0..2 {
                for (&a, &b) in cur.loads[k].iter().zip(&p.loads[k]) {
                    let x = a as i64 - b as i64;
                    if *d.get_or_insert(x) != x {
                        delta = false;
                    }
                }
            }
            st.bc[6] += delta as u64;
            if let (Some((a, n)), Some((b, _))) = (cur.args, p.args) {
                st.bc[8] += 1;
                st.bc[7] += (a == b + n as u64) as u64;
            }
            let e = st.bc_pairs.entry((vh, ph)).or_insert([0; 5]);
            e[0] += 1;
            e[1] += du as u64;
            e[2] += dr as u64;
            e[3] += images as u64;
            e[4] += (images && ranges) as u64;
        } else {
            if st.bc_run > 0 {
                st.bc[2] += 1;
                let b = match st.bc_run + 1 {
                    2 => 0,
                    3..=4 => 1,
                    5..=8 => 2,
                    9..=16 => 3,
                    17..=64 => 4,
                    _ => 5,
                };
                st.bc_runs[b] += 1;
            }
            st.bc_run = 0;
        }
        st.bc_prev = Some(Box::new(cur));
    }

    pub fn draw_end_planned(&mut self, planned: Result<super::draws::Plan, &'static str>) {
        self.draw_end_inner(None, Some(planned));
    }

    fn draw_end_inner(&mut self, from: Option<(&::native::pm4::Regs, &::native::pm4::DrawState, &::native::pm4::Command)>, planned: Option<Result<super::draws::Plan, &'static str>>) {
        let regs = from.map(|f| f.0);
        let stages = std::mem::take(&mut self.stages);
        if !self.active() {
            return;
        }
        let vs = stages.iter().position(|s| s.kind == 2);
        let ps = stages.iter().position(|s| s.kind == 1);
        let plan = if !super::draws::on() {
            Err("draws off")
        } else if vs.is_none_or(|i| !stages[i].ok) || ps.is_some_and(|i| !stages[i].ok) {
            Err("stages not recorded whole")
        } else {
            let writes = stages.iter().any(|s| s.prog.writes);
            match (planned, from) {
                (Some(p), _) => p,
                (None, Some((regs, ds, cmd))) => super::draws::plan(regs, ds, cmd, ps.map(|i| stages[i].prog.mrt), writes),
                (None, None) => Err("no plan and no registers"),
            }
        };
        let plan = match plan {
            Ok(p) if trace_target().0 != 0 && p.colors.iter().any(|c| c.is_some_and(|c| c.key.base == trace_target().0)) => {
                if self.flips >= trace_target().1 && self.flips < trace_target().1 + 40 {
                    let t = trace_target().0;
                    let (vh, ph) = (vs.map_or(0, |i| stages[i].prog.hash), ps.map_or(0, |i| stages[i].prog.hash));
                    let i = p.colors.iter().position(|c| c.is_some_and(|c| c.key.base == t)).unwrap_or(0);
                    let (b, m) = (p.desc.blend[i], p.desc.masks[i]);
                    let seq = TRACE_TARGET_SEQ.fetch_add(1, Ordering::Relaxed) as u32;
                    let mut g = TRACE_TARGET_SUM.lock();
                    match g.iter_mut().find(|e| e.0 == vh && e.1 == ph && e.2 == b && e.3 == m) {
                        Some(e) => e.4 += 1,
                        None => g.push((vh, ph, b, m, 1, seq)),
                    }
                }
                if trace_target_on(self.flips) {
                    let t = trace_target().0;
                    let parts: Vec<String> = p.colors.iter().enumerate().filter_map(|(i, c)| c.filter(|c| c.key.base == t).map(|c| format!("MRT{i} {:?} {}x{} mip {} slice {}, CB_BLEND {:#x}, mask {:#x}", c.key.format, c.key.width, c.key.height, c.mip, c.slice, p.desc.blend[i], p.desc.masks[i]))).collect();
                    crate::info!("native exec: trace target at flip {}: a draw, vs {:016x} ps {:016x}: {}; depth {:?}; extent {:?}", self.flips, vs.map_or(0, |i| stages[i].prog.hash), ps.map_or(0, |i| stages[i].prog.hash), parts.join("; "), p.depth.as_ref().map(|(d, _)| (d.key.base, d.key.format)), p.extent);
                }
                p
            }
            Ok(p) if trace_target().0 != 0 && p.depth.as_ref().is_some_and(|(d, _)| d.key.base == trace_target().0) => {
                if trace_target_on(self.flips) {
                    let (d, _) = p.depth.as_ref().unwrap();
                    crate::info!("native exec: trace target at flip {}: a draw into it as depth, vs {:016x} ps {:016x}: {:?} {}x{}x{} mip {} slice {}; colours {}; extent {:?}", self.flips, vs.map_or(0, |i| stages[i].prog.hash), ps.map_or(0, |i| stages[i].prog.hash), d.key.format, d.key.width, d.key.height, d.key.layers, d.mip, d.slice, p.colors.iter().flatten().count(), p.extent);
                }
                p
            }
            Ok(p) => p,
            Err(why) => {
                *self.stats.draw_skips.entry(why).or_insert(0) += 1;
                // (Every frame drawn: each left-out draw's first time, with why, as for dispatches.)
                if continuous() && !matches!(why, "no targets and no memory writes" | "rasterization killed") {
                    let (vh, ph) = (vs.map_or(0, |i| stages[i].prog.hash), ps.map_or(0, |i| stages[i].prog.hash));
                    if self.stats.left_out_logged.len() < 96 && self.stats.left_out_logged.insert((vh, ph, why)) {
                        let st: Vec<String> = stages.iter().filter(|s| !s.ok).map(|s| format!("{} {:016x}: {}", ["cs", "ps", "vs"][(s.kind).min(2) as usize], s.prog.hash, s.why)).collect();
                        crate::info!("native exec: left out at walk flip {}: draw vs {vh:016x} ps {ph:016x} ({why}): {}", self.flips, if st.is_empty() { "-".to_string() } else { st.join("; ") });
                    }
                }
                if why == "stages not recorded whole" && self.exact && self.stats.whole_reports < 8 {
                    self.stats.whole_reports += 1;
                    let st: Vec<String> = stages.iter().filter(|s| !s.ok).map(|s| format!("{} {:016x}: {}", ["cs", "ps", "vs"][(s.kind).min(2) as usize], s.prog.hash, s.why)).collect();
                    crate::info!("native exec: a draw left out, its stages not recorded whole: {}", st.join("; "));
                }
                if self.exact && regs.is_some_and(traced_depth_bound) {
                    let vsh = vs.map_or(0, |i| stages[i].prog.hash);
                    let psh = ps.map_or(0, |i| stages[i].prog.hash);
                    crate::info!("native exec: trace depth: draw left out ({why}): vs {vsh:016x} ps {psh:016x}");
                }
                // (`DS_NATIVE_EXEC_LOG_SKIPS=<n>`, diagnosis: the first n draws left out as writing
                // nothing, with what made them so: the colour mode, the target and format masks
                // against the pixel stage's exports.)
                if why == "no targets and no memory writes" && SKIP_LOGS.load(Ordering::Relaxed) < log_skips() {
                    SKIP_LOGS.fetch_add(1, Ordering::Relaxed);
                    let r = |byte: u32| regs.map_or(0, |rg| rg.get(::native::pm4::Space::Context, (byte - 0x28000) / 4));
                    let exports = ps.map(|i| super::draws::mrt_mask(&stages[i].prog.insts));
                    let exp_insts = ps.map_or(0, |i| stages[i].prog.insts.iter().filter(|x| x.enc == rdna::Enc::Exp).count());
                    crate::info!(
                        "native exec: a draw left out as writing nothing at flip {}: vs {:016x} ps {:016x} (its exports' targets {:#x}, {} export instructions, {} instructions), CB_COLOR_CONTROL {:#x} (mode {}), CB_TARGET_MASK {:#x} & CB_SHADER_MASK {:#x}, SPI_SHADER_COL_FORMAT {:#x}, CB_COLOR0_INFO {:#x}, DB_Z_INFO {:#x}, DB_STENCIL_INFO {:#x}, DB_DEPTH_CONTROL {:#x}",
                        self.flips,
                        vs.map_or(0, |i| stages[i].prog.hash),
                        ps.map_or(0, |i| stages[i].prog.hash),
                        exports.unwrap_or(0),
                        exp_insts,
                        ps.map_or(0, |i| stages[i].prog.insts.len()),
                        r(0x28808),
                        (r(0x28808) >> 4) & 7,
                        r(0x28238),
                        r(0x2823C),
                        r(0x28714),
                        r(0x28C70),
                        r(0x28040),
                        r(0x28044),
                        r(0x28800)
                    );
                }
                // (A draw that writes nothing taints nothing.)
                if matches!(why, "no targets and no memory writes" | "rasterization killed") {
                    self.skipped_draw();
                    return;
                }
                let origin = self.root(format!("left-out draws ({why})"));
                for s in &stages {
                    let ranges = s.sources().ranges.clone();
                    self.note_skipped(s.prog, &ranges, origin);
                    let (_, stored) = self.handle_bases(s.prog, &s.pre.rec);
                    for b in stored {
                        self.taint_base(b, origin);
                    }
                }
                if let Some(rg) = regs {
                    self.draw_targets(rg, origin);
                }
                self.skipped_draw();
                return;
            }
        };
        // (Indirect arguments or counts written by left-out work are not the console's: left out.)
        if plan.reads.iter().any(|&(a, n)| in_span(a, n) && self.rule.tainted.overlaps(a >> 12, ((a + n.max(1) - 1) >> 12) + 1)) {
            *self.stats.draw_skips.entry("indirect arguments from left-out work").or_insert(0) += 1;
            if regs.is_some_and(traced_depth_bound) {
                crate::info!("native exec: trace depth: draw left out (indirect arguments from left-out work): vs {:016x}", vs.map_or(0, |i| stages[i].prog.hash));
            }
            // (Its arguments' own origin: what left them tainted.)
            let pages: Vec<(u64, u64)> = plan.reads.iter().map(|&(a, n)| (a >> 12, ((a + n.max(1) - 1) >> 12) + 1)).collect();
            let o = self.origin_of(&pages, &[]);
            let vs_hash = vs.map_or(0, |i| stages[i].prog.hash);
            self.note_taint(vs_hash ^ 0x5EED, o);
            let origin = self.root("left-out draws (indirect arguments from left-out work)".to_string());
            for s in &stages {
                let ranges = s.sources().ranges.clone();
                self.note_skipped(s.prog, &ranges, origin);
                let (_, stored) = self.handle_bases(s.prog, &s.pre.rec);
                for b in stored {
                    self.taint_base(b, origin);
                }
            }
            if let Some(rg) = regs {
                    self.draw_targets(rg, origin);
                }
            self.skipped_draw();
            return;
        }
        // (The draw before it again but for its indirect record, one stride on: one more record of
        // that draw's op, `join_draw`.)
        if draw_runs() && self.join_draw(&stages, vs, ps, &plan) {
            if prog_census() {
                prog_census_note(1, vs.map_or(0, |i| stages[i].prog.hash), ps.map_or(0, |i| stages[i].prog.hash), true, true, true);
            }
            return;
        }
        let t = Tick::now();
        // The memory rule and the taint, as for a dispatch, over both stages and the indices.
        let page_span = |base: u64, size: u64| (base >> 12)..=((base + size.min(RANGE_CAP).max(1) - 1) >> 12);
        let mut tainted = false;
        let mut stored_all = Vec::new();
        let mut in_pages: Vec<(u64, u64)> = Vec::new();
        let mut in_bases: Vec<u64> = Vec::new();
        // (Read only for the taint: none while nothing is tainted, `walk_lists`.)
        let quiet = walk_lists() && self.rule.tainted.is_empty() && self.rule.tainted_bases.is_empty();
        for s in stages.iter().filter(|_| !quiet) {
            let ranges = &s.sources().ranges;
            let (read, stored) = self.handle_bases(s.prog, &s.pre.rec);
            tainted |= (!self.rule.tainted.is_empty()
                && ranges.iter().any(|&(_, base, size)| {
                    let r = page_span(base, size);
                    self.rule.tainted.overlaps(*r.start(), *r.end() + 1)
                }))
                || read.iter().chain(&stored).any(|b| self.rule.tainted_bases.contains(b));
            in_pages.extend(ranges.iter().map(|&(_, base, size)| {
                let r = page_span(base, size);
                (*r.start(), *r.end() + 1)
            }));
            in_bases.extend(read.iter().chain(&stored));
            stored_all.extend(stored);
        }
        let draw_prog = ps.map_or(stages[vs.unwrap()].prog.hash, |i| stages[i].prog.hash);
        // (`DS_NATIVE_EXEC_TRACE_DEPTH`: the first draws into that surface in a checked frame, their
        // vertex stage's user data, the pointer chains from it read by hand and the buffer ranges
        // the record resolved, to tell the record's inputs from guest memory's.)
        // (`DS_NATIVE_EXEC_TRACE_DEPTH`: an indirect draw's arguments and counts, and the programs
        // that wrote their pages in the frame so far; the arguments' first record as the walk sees
        // them.)
        if self.exact && regs.is_some_and(traced_depth_bound) && !plan.reads.is_empty() && self.stats.arg_traces < 40 {
            self.stats.arg_traces += 1;
            let vsh = stages[vs.unwrap()].prog.hash;
            let mut parts: Vec<String> = Vec::new();
            for &(a, n) in &plan.reads {
                let p = a >> 12;
                let ws: Vec<String> = self.rule.log.iter().rev().filter(|(f, e, _)| *f <= p && p < *e).take(3).map(|(_, _, w)| format!("{w:016x}")).collect();
                let head = (0..(n.min(20) / 4)).map(|k| guest_value(a + 4 * k, false).map_or("?".to_string(), |v| format!("{v:x}"))).collect::<Vec<_>>().join(" ");
                parts.push(format!("{a:#x}+{n:#x} [{head}] own {} written by {}", self.rule.own.contains(p), if ws.is_empty() { "none in the frame".to_string() } else { ws.join("<") }));
            }
            crate::info!("native exec: trace depth: indirect draw vs {vsh:016x} {:?}: {}", plan.args, parts.join("; "));
        }
        let mut xdump: Option<(u64, Vec<(String, u64, u64)>)> = None;
        let mut is_target = false;
        if self.exact && regs.is_some_and(traced_depth_bound) {
            self.stats.depth_walked += 1;
            let t = BISECT_TARGET.load(Ordering::Relaxed);
            is_target = depth_bisect_on() && t != 0 && t == self.stats.depth_walked && !self.target_dumped;
        }
        let eligible = self.stats.chain_traces < trace_depth_count()
            && self.stats.depth_walked >= trace_depth_from()
            && (trace_depth_vs().is_empty() || vs.is_some_and(|i| trace_depth_vs().contains(&stages[i].prog.hash)))
            && (!trace_depth_indirect() || !plan.reads.is_empty());
        if self.exact && regs.is_some_and(traced_depth_bound) && (eligible || is_target) {
            if is_target {
                self.target_dumped = true;
                crate::info!("native exec: depth bisect: the found draw, number {} of the checked frame's into the traced depth, traced", self.stats.depth_walked);
            } else {
                self.stats.chain_traces += 1;
            }
            let s = &stages[vs.unwrap()];
            let rd64 = |a: u64| -> Option<u64> { guest_value(a, true) };
            let u = |i: usize| s.pre.user.get(i).copied().unwrap_or(0) as u64;
            let t = (u(0) | (u(1) << 32)) & ((1 << 48) - 1);
            let words = |a: u64, n: u64| -> String { (0..n).map(|k| guest_value(a + 4 * k, false).map_or("?".to_string(), |v| format!("{v:08x}"))).collect::<Vec<_>>().join(" ") };
            let p = rd64(t + 0x10).unwrap_or(0) & ((1 << 48) - 1);
            let a = rd64(t).unwrap_or(0) & ((1 << 48) - 1);
            let b = rd64(t + 8).unwrap_or(0) & ((1 << 48) - 1);
            let ranges = s.sources().ranges.clone();
            let rs: Vec<String> = ranges.iter().map(|(r, base, size)| format!("r{r} {base:#x}+{size:#x}")).collect();
            // (The draw's inputs to the run's folder, for an offline transform of its vertices.)
            if let (Some(dir), Some((ia, ib)), true) = (crate::run_dir(), plan.indices, (!self.dumps_done && self.depth_frames >= trace_depth_skip()) || is_target) {
                let dir = dir.join("draws");
                let _ = std::fs::create_dir_all(&dir);
                let n = if is_target || trace_depth_from() > 1 || !trace_depth_vs().is_empty() || trace_depth_indirect() { self.stats.depth_walked } else { self.stats.chain_traces };
                let mut all = vec![("indices".to_string(), ia, ib)];
                all.extend(ranges.iter().map(|(r, base, size)| (format!("r{r}"), *base, *size)));
                all.push(("b".to_string(), b, 0x300));
                all.extend(plan.reads.iter().enumerate().map(|(i, &(a, len))| (format!("args{i}"), a, len)));
                // (A range another traced draw dumped already is named in the meta only; the
                // view block each time: the executor's changes between passes.)
                let mut list = Vec::new();
                let mut meta = format!("vs {:016x}\nuser {:?}\nslice {slice}\nargs {:?}\ntable {t:#x}\nP {p:#x}\nA {a:#x}\nB {b:#x}\ncopies before it {}\n", s.prog.hash, &s.pre.user, plan.args, self.stats.copy_dumps, slice = plan.depth.as_ref().map_or(0, |(d, _)| d.slice));
                for (name, at, len) in all {
                    meta.push_str(&format!("range {name} {at:#x} {len:#x}\n"));
                    if name != "b" && !self.dumped.insert((at, len)) {
                        continue;
                    }
                    if len > 0 && len <= (64 << 20) && readable(at, len) {
                        let v = unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) };
                        let _ = std::fs::write(dir.join(format!("{n}-{name}-{at:x}.bin")), v);
                    }
                    list.push((name, at, len));
                }
                let _ = std::fs::write(dir.join(format!("{n}-meta.txt")), meta);
                xdump = Some((n, list));
                self.stats.draw_dumps += 1;
            }
            // (Who wrote B's page in the frame so far: the walk's write log, 0 for the CP.)
            let bp = (b + 0xc0) >> 12;
            let bw: Vec<String> = self.rule.log.iter().enumerate().filter(|(_, (f, e, _))| *f <= bp && bp < *e).map(|(i, (_, _, w))| format!("#{i} {w:016x}")).collect();
            let ol = self.own_loads(s.sources());
            let all = s.sources().loads.clone();
            crate::info!("native exec: trace depth: B's page {:#x}: own {}, its writers in the frame's log ({} entries): {}; the vertex stage's loads {:x?}, from the mirror {:x?}", bp << 12, self.rule.own.contains(bp), self.rule.log.len(), bw.join(", "), all, ol);
            crate::info!(
                "native exec: trace depth: vs {:016x} user {:?}; table {t:#x}: [{}]; at +0x10 {p:#x}: its V# at +0x10 [{}]; A {a:#x}: V# at +0x10 [{}], +0x40 [{}]; B {b:#x}: +0xc0 [{}]; the record's buffer ranges: {}",
                s.prog.hash,
                &s.pre.user,
                words(t, 4),
                words(p + 0x10, 4),
                words(a + 0x10, 4),
                words(a + 0x40, 4),
                words(b + 0xc0, 16),
                rs.join(", ")
            );
        }
        if tainted {
            let o = self.origin_of(&in_pages, &in_bases);
            self.note_taint(draw_prog, o);
        } else if continuous() && !self.rule.tainted_bases.is_empty() {
            // (Its targets, drawn clean, are the console's again.)
            for b in plan.colors.iter().flatten().map(|c| c.key.base).chain(plan.depth.as_ref().map(|(d, _)| d.key.base)) {
                self.rule.tainted_bases.remove(&b);
            }
        }
        let mut ups = Vec::new();
        // (Each stage's buffer ranges once, for the snapshot and the rule.)
        // (Borrowed from the stages, not copied: the walk's copies and allocations were ~35% of its
        // thread at the level load, run -155750.)
        let stage_ranges: Vec<&[(usize, u64, u64)]> = stages.iter().map(|s| &s.sources().ranges[..]).collect();
        // (Under a wait's snapshot, as for dispatches.)
        let t_s = Tick::now();
        let snap = match self.snap_of.get(&self.queue).copied().filter(|_| !exec_takes()) {
            None if exec_takes() => None,
            Some(k) => {
                let mut sr: Vec<(u64, u64)> = [vs, ps].into_iter().flatten().flat_map(|i| stages[i].sources().loads.iter().map(|&(_, a, n)| (a & !3, 4 * n as u64))).collect();
                for (s, &ranges) in stages.iter().zip(&stage_ranges) {
                    for &(r, base, size) in ranges {
                        if !s.prog.plan.resources.get(r).is_some_and(|x| x.written) && size <= snap_range_max() {
                            sr.push((base, size));
                        }
                    }
                }
                if continuous() {
                    for s in &stages {
                        for &(_, a, _) in &s.sources().images {
                            sr.push((a & !3, 32));
                        }
                    }
                }
                self.snap_add(k, &sr);
                Some(k)
            }
            None => None,
        };
        self.stats.ns_snap += t_s.elapsed().as_nanos() as u64;
        // (The draw's read-only inputs, the first time its program draws in the checked frame,
        // for the check's report of them: `Rule::inputs`.)
        let t_t = Tick::now();
        let first_here = self.exact && !self.rule.inputs.contains_key(&draw_prog);
        let mut ins: Vec<(u64, u64)> = Vec::new();
        let mut ins_unreadable = 0u64;
        // (Alone mode: the buffers the draw's programs store to, written back like a dispatch's:
        // the engine's counters and statistics the CPU reads back may be a pixel program's.)
        let mut dwr: Vec<(u64, u64)> = Vec::new();
        for (s, &ranges) in stages.iter().zip(&stage_ranges) {
            for &(r, base, size) in ranges {
                let write = s.prog.plan.resources.get(r).is_some_and(|x| x.written);
                if write && alone() {
                    dwr.push((base, size));
                }
                self.take(base, size, write, s.prog.hash, &mut ups);
                if first_here && !write && in_span(base, size) {
                    ins.push((base, size.min(16 << 20)));
                    ins_unreadable += self.last_unreadable;
                }
                if write && tainted && in_span(base, size) {
                    let r = page_span(base, size);
                    self.taint_range(*r.start(), *r.end() + 1, (false, draw_prog));
                } else if write && !tainted && continuous() && in_span(base, size) && !self.rule.tainted.is_empty() {
                    let r = page_span(base, size);
                    self.rule.tainted.remove(*r.start(), *r.end() + 1);
                }
            }
        }
        if let Some((a, n)) = plan.indices {
            self.take(a, n, false, 0, &mut ups);
            if first_here && in_span(a, n) {
                ins.push((a, n.min(16 << 20)));
            }
        }
        // (An indirect draw's records page as the rule finds it before taking it: the
        // executor's own, checked in this submission, its hash as the rule last knew it.)
        // (These notes and the writers' lists below serve the huge records' warning alone, which
        // reads the records back only with `DS_NATIVE_EXEC_GUARD_READ=1`: made for every indirect
        // draw they were ~15% of the walk in heavy views, ~6,000 a flip, run -231318.)
        let args_note = match plan.args {
            ::native::exec::DrawArgs::Indirect { args, .. } if guard_read() && in_span(args, 4) => {
                let p0 = args >> 12;
                let now = if readable(p0 << 12, PAGE) { page_hash(p0 << 12) } else { 0 };
                format!("own {}, checked {}, the rule's hash {}, uploaded at the walk {}", self.rule.own.contains(p0), self.rule.checked.contains(p0), match self.rule.hashes.get(&p0) { Some(&h) if h == now => "as guest memory's", Some(_) => "other than guest memory's", None => "none" }, "?")
            }
            _ => String::new(),
        };
        let ups_before = ups.len();
        for &(a, n) in &plan.reads {
            self.take(a, n.min(4 << 20), false, 0, &mut ups);
            if first_here && in_span(a, n) {
                ins.push((a, n.min(4 << 20)));
            }
        }
        let args_up = match plan.args {
            ::native::exec::DrawArgs::Indirect { args, .. } => ups[ups_before.min(ups.len())..].contains(&(args >> 12)),
            _ => false,
        };
        if first_here {
            self.rule.inputs.insert(draw_prog, (ins, ins_unreadable));
        }
        // (Draws' rule and copies timed too: until 2026-11-28 only dispatches' were, ~11 ms a
        // flip of the walk unaccounted at the main menu.)
        if exec_takes() {
            for i in [vs, ps].into_iter().flatten() {
                for &(_, a, n) in &stages[i].sources().loads {
                    if n > 0 && in_window(a & !3, 4 * n as u64) {
                        self.take(a & !3, 4 * n as u64, false, 0, &mut ups);
                    }
                }
            }
        }
        // (The loads the programs read on the GPU, from the mirror: their pages taken alike.)
        for s in [vs, ps].into_iter().flatten() {
            for &(a, n) in &stages[s].sources().gpu {
                self.take_gpu_load(a, n, &mut ups);
            }
        }
        let gl: Vec<(u64, u32, u64)> = if gpu_loads_check() > 0 {
            [vs, ps].into_iter().flatten().flat_map(|s| {
                let h = stages[s].prog.hash;
                stages[s].sources().gpu.iter().map(move |&(a, n)| (a, n, h))
            }).collect()
        } else {
            Vec::new()
        };
        self.stats.ns_take_draws += t_t.elapsed().as_nanos() as u64;
        let t_u = Tick::now();
        self.upload(ups);
        self.stats.ns_upload_draws += t_u.elapsed().as_nanos() as u64;
        if tainted {
            for b in stored_all {
                self.taint_base(b, (false, draw_prog));
            }
            for c in plan.colors.iter().flatten() {
                self.taint_base(c.key.base, (false, draw_prog));
            }
        }
        if tainted {
            // (Planes it writes only: the depth plane when it writes depth, the stencil plane at
            // its own address when it writes stencil.)
            if let Some((d, _)) = &plan.depth {
                if plan.dynamic.z_write {
                    self.taint_base(d.key.base, (false, draw_prog));
                }
            }
            let r = |byte: u32| regs.map_or(0, |rg| rg.get(::native::pm4::Space::Context, (byte - 0x28000) / 4));
            if plan.dynamic.s_test && (r(0x28430) | r(0x28434)) & 0x00FF_0000 != 0 {
                let stencil_base = ((r(0x2804C) as u64) << 8) | ((r(0x2806C) as u64 & 0xFF) << 40);
                self.taint_base(stencil_base, (false, draw_prog));
            }
        }
        if watch_on(self.flips) {
            let t: Vec<String> = plan.colors.iter().flatten().chain(plan.depth.as_ref().map(|(d, _)| d)).filter(|s| watched(s.key.base)).map(|s| format!("{:#x} {}x{} {:?}", s.key.base, s.key.width, s.key.height, s.key.format)).collect();
            if !t.is_empty() {
                crate::info!("native exec: watch at walk flip {}: a draw (vs {:016x}) into [{}]", self.flips, draw_prog, t.join(", "));
            }
        }
        for s in plan.colors.iter().flatten().chain(plan.depth.as_ref().map(|(d, _)| d)) {
            if s.meta != 0 && self.metas.insert(s.meta, (s.key, s.clear)).is_none_or(|old| old.0 != s.key) {
                let per = crate::gpu::images::meta_layer_bytes(&s.key);
                let n = if per.is_some() { s.key.layers.min(128) as u64 } else { 1 };
                for j in 0..n {
                    self.meta_blocks.insert((s.meta + j * per.unwrap_or(0)) >> 16);
                }
            }
            self.image_bases.insert(s.key.base);
        }
        let vs_own_loads = self.own_loads(stages[vs.unwrap()].sources());
        let ps_own_loads = ps.map_or(Vec::new(), |i| self.own_loads(stages[i].sources()));
        let args_writers: Vec<u64> = match plan.args {
            ::native::exec::DrawArgs::Indirect { args, .. } if guard_read() => {
                let p0 = args >> 12;
                // (Its last 4,096 entries: the whole log, grown over the checks' interval, scanned for
                // every indirect draw took a large part of ~11 ms a flip unaccounted at the main
                // menu with checks every 600; the list serves a diagnostic warning only.)
                self.rule.log.iter().rev().take(4096).filter(|(f, e, _)| *f <= p0 && p0 < *e).map(|&(_, _, w)| w).collect()
            }
            _ => Vec::new(),
        };
        let args_note = if args_note.is_empty() { args_note } else { args_note.replace("uploaded at the walk ?", &format!("uploaded at the walk {args_up}")) };
        // (`Exec::draw_join`: what the draw reads and writes of memory, as spans, and whether it may
        // share a rendering instance with draws before it that write: it writes no buffer it also
        // reads but by atomics, and every buffer it writes has its range. Storage images it writes
        // do not keep it out: the order of such stores between draws is the title's own syncs',
        // ACQUIRE_MEM and EVENT_WRITE, which end a batch (`Op::Barrier`), as on the console, and
        // what the batch's copies and guard passes read before its instance is buffer memory.)
        let join = {
            let grow = |s: &mut Option<(u64, u64)>, a: u64, n: u64| {
                let e = a.saturating_add(n.max(1));
                *s = Some(s.map_or((a, e), |(lo, hi)| (lo.min(a), hi.max(e))));
            };
            let (mut ok, mut rs, mut ws) = (true, None, None);
            for (s, &ranges) in stages.iter().zip(&stage_ranges) {
                for (r, x) in s.prog.plan.resources.iter().enumerate() {
                    let buffer = matches!(x.kind, rdna::analysis::ResKind::Buffer | rdna::analysis::ResKind::Global);
                    if x.written && ((buffer && ((x.read && !x.atomic) || !ranges.iter().any(|&(i, _, _)| i == r))) || (!buffer && !join_images())) {
                        ok = false;
                    }
                }
                for &(r, base, size) in ranges {
                    if s.prog.plan.resources.get(r).is_some_and(|x| x.written) {
                        grow(&mut ws, base, size);
                    } else {
                        grow(&mut rs, base, size);
                    }
                }
                for &(_, a, n) in &s.sources().loads {
                    grow(&mut rs, a & !3, 4 * n as u64);
                }
            }
            if let Some((a, n)) = plan.indices {
                grow(&mut rs, a, n);
            }
            for &(a, n) in &plan.reads {
                grow(&mut rs, a, n);
            }
            (ok, rs, ws)
        };
        if batch_census() {
            self.batch_census_draw(&stages, vs.unwrap(), ps, &plan);
        }
        if group_census() > 0 {
            let mut mem: Vec<(u64, u64, bool)> = Vec::new();
            for (s, &ranges) in stages.iter().zip(&stage_ranges) {
                mem.extend(ranges.iter().map(|&(r, b, n)| (b, n, s.prog.plan.resources.get(r).is_some_and(|x| x.written))));
                mem.extend(s.sources().images.iter().filter_map(|&(_, t, k)| tsharp_base(t).map(|b| (b, 0, matches!(k, 1 | 2)))));
            }
            mem.extend(plan.indices.iter().map(|&(a, n)| (a, n, false)));
            mem.extend(plan.reads.iter().map(|&(a, n)| (a, n, false)));
            mem.extend(plan.colors.iter().flatten().map(|c| (c.key.base, 0, true)));
            mem.extend(plan.depth.iter().map(|(d, _)| (d.key.base, 0, true)));
            gc_note(self.queue, "draw", draw_prog, &mem);
        }
        // (The stages' records with their user words and sources into the op as they are,
        // `RecRef`: moved apart, ~3% of the walk in heavy views, run -005705.)
        drop(stage_ranges);
        let rec_of = |i: usize| (stages[i].prog, stages[i].w, RecRef::new(stages[i].pre.clone()));
        let (vsr, psr) = (rec_of(vs.unwrap()), ps.map(rec_of));
        let op = DrawOp { vs: vsr, ps: psr, plan, cond: self.cond, vs_own_loads, ps_own_loads, snap, loads_done: false, h: self.load_h, xdump, args_writers, args_note, args_log_at: self.rule.log.len(), args_after: Vec::new(), wb: if alone() { alone_wb(&dwr, self.queue) } else { Vec::new() }, join, gpu: gl };
        if prog_census() {
            let ph = |p: &Option<(&'static Prog, &'static Writer<'static>, RecRef)>| p.as_ref().map_or(0, |x| x.0.hash);
            let after = matches!(self.ops.last(), Some(Op::Draw(d)) if d.vs.0.hash == op.vs.0.hash && ph(&d.ps) == ph(&op.ps));
            prog_census_note(1, op.vs.0.hash, ph(&op.ps), after, matches!(op.plan.args, ::native::exec::DrawArgs::Indirect { .. }), false);
        }
        self.ops.push(Op::Draw(Box::new(op)));
        self.stats.draws += 1;
        self.stats.ns += t.elapsed().as_nanos() as u64;
    }

    pub fn skipped_draw(&mut self) {
        *self.stats.skipped.entry("draws").or_insert(0) += 1;
    }

    /// Core system 3's first form (NATIVE-DESIGN.md 8.3, `draw_runs`): a draw that is the one
    /// before it again (the stretch's last op: the same programs, user data, records, state,
    /// targets and indices, nothing walked between them, no memory written, the same condition and
    /// hand-over) but for its single indirect record, laid one stride past that op's records, joins
    /// it as one record more: one multi-draw for the run (each record its own first instance), one
    /// guard job, and the walk's and the executor's per-draw work done once. Only its record's take
    /// is its own. The title's GPU-driven item draws come so (NATIVE-FINDINGS.md 2026-12-02, the
    /// batch census).
    fn join_draw(&mut self, stages: &[Stage], vs: Option<usize>, ps: Option<usize>, plan: &super::draws::Plan) -> bool {
        use ::native::exec::DrawArgs;
        let DrawArgs::Indirect { args, max: 1, stride, count: None, index } = plan.args else { return false };
        let Some(vi) = vs else { return false };
        if self.exact || guard_read() || gpu_loads_check() > 0 || self.ops.len() <= self.stretch_start || !self.rule.tainted.is_empty() || !self.rule.tainted_bases.is_empty() {
            return false;
        }
        let (cond, h) = (self.cond, self.load_h);
        let Some(Op::Draw(d)) = self.ops.last_mut() else { return false };
        let DrawArgs::Indirect { args: pa, max: pm, stride: pst, count: None, index: pi } = d.plan.args else { return false };
        if pst != stride || pi != index || pm >= DRAW_RUN_MAX || pa + pm as u64 * stride as u64 != args {
            return false;
        }
        if d.cond != cond || d.h != h || d.snap.is_some() || !d.wb.is_empty() || d.join.2.is_some() || d.xdump.is_some() {
            return false;
        }
        // (The same record: one the pre-walk kept, or the same words.)
        let same = |x: &(&'static Prog, &'static Writer<'static>, RecRef), s: &Stage| std::ptr::eq(x.0, s.prog) && std::ptr::eq(x.1, s.w) && ((x.2.own.is_none() && std::sync::Arc::ptr_eq(&x.2.pre, &s.pre)) || (x.2.words() == &s.pre.rec[..] && x.2.user() == &s.pre.user[..] && x.2.code() == s.pre.addr));
        if !same(&d.vs, &stages[vi]) {
            return false;
        }
        match (&d.ps, ps) {
            (None, None) => {}
            (Some(x), Some(i)) if same(x, &stages[i]) => {}
            _ => return false,
        }
        if !plan_same_but_args(&d.plan, plan) {
            return false;
        }
        let n = (pm + 1) as u64 * stride as u64;
        d.plan.args = DrawArgs::Indirect { args: pa, max: pm + 1, stride, count: None, index };
        d.plan.reads = vec![(pa, n)];
        d.join.1 = Some(d.join.1.map_or((pa, pa + n), |(lo, hi)| (lo.min(pa), hi.max(pa + n))));
        // (Its record's pages taken as the draw's own were.)
        let mut ups = Vec::new();
        self.take(args, stride as u64, false, 0, &mut ups);
        self.upload(ups);
        self.stats.draws += 1;
        self.stats.draws_joined += 1;
        true
    }

    /// New heap indices from the title side's registry: for the executor,
    /// and their image bases kept here (taint).
    pub fn views(&mut self, views: Vec<(u32, [u32; 8], View)>, samplers: Vec<(u32, [u32; 4], bool)>) {
        for (i, t, v) in &views {
            let base = ((t[0] as u64) << 8) | (((t[1] & 0xFF) as u64) << 40);
            self.idx_base.insert((v.storage, *i), base);
            self.image_bases.insert(base);
        }
        self.ops.push(Op::Views(views, samplers));
    }

    /// A draw's render targets (colour targets whose format is set, the
    /// depth target): written by work the executor leaves out.
    pub fn draw_targets(&mut self, regs: &::native::pm4::Regs, origin: (bool, u64)) {
        use ::native::pm4::Space;
        let r = |byte: u32| regs.get(Space::Context, (byte - 0x28000) / 4);
        // (Only what the draw can write: colour targets its write masks enable in the normal
        // colour mode; the depth surface when it writes depth or stencil or clears them. A
        // translucent particle tests the scene depth without writing it: tainting it took
        // the whole depth chain out of the check.)
        let target_mask = r(0x28238) & r(0x2823C);
        if (r(0x28808) >> 4) & 7 == 1 {
            for n in 0..8u32 {
                if (target_mask >> (4 * n)) & 0xF != 0 && (r(0x28C70 + 0x3C * n) >> 2) & 0x1F != 0 {
                    let base = ((r(0x28C60 + 0x3C * n) as u64) << 8) | ((r(0x28E40 + 4 * n) as u64 & 0xFF) << 40);
                    self.taint_base(base, origin);
                }
            }
        }
        let (zinfo, sinfo, dctl, db_render) = (r(0x28040), r(0x28044), r(0x28800), r(0x28000));
        let z_write = zinfo & 3 != 0 && dctl & 2 != 0 && dctl & 4 != 0;
        let s_write = sinfo & 1 != 0 && dctl & 1 != 0 && (r(0x28430) | r(0x28434)) & 0x00FF_0000 != 0;
        // (Each plane at its own address: a draw writing only stencil leaves the depth plane,
        // which the depth chain reads, as the executor's work made it.)
        if zinfo & 3 != 0 && (z_write || db_render & 1 != 0) {
            let base = ((r(0x28048) as u64) << 8) | ((r(0x28068) as u64 & 0xFF) << 40);
            self.taint_base(base, origin);
        }
        if sinfo & 1 != 0 && (s_write || db_render & 2 != 0) {
            let stencil_base = ((r(0x2804C) as u64) << 8) | ((r(0x2806C) as u64 & 0xFF) << 40);
            self.taint_base(stencil_base, origin);
        }
    }

    /// The image bases a record's handles name: (sampled or read, storage).
    fn handle_bases(&self, prog: &Prog, rec: &[u32]) -> (Vec<u64>, Vec<u64>) {
        use rdna::translate::native::HandleKind as H;
        let (mut read, mut stored) = (Vec::new(), Vec::new());
        for h in &prog.layout.handles {
            let at = h.at as usize;
            let idx = |k: usize| rec.get(at + k).copied().unwrap_or(0);
            match h.kind {
                H::Sampled { .. } => read.extend(self.idx_base.get(&(false, idx(0)))),
                H::Sampled3dOr2d { .. } => {
                    read.extend(self.idx_base.get(&(false, idx(0))));
                    read.extend(self.idx_base.get(&(false, idx(1))));
                }
                H::Storage { .. } | H::StorageMips { .. } => stored.extend(self.idx_base.get(&(true, idx(0)))),
                H::Table { .. } => {
                    for k in 0..::native::record::TABLE_LEN as usize {
                        read.extend(self.idx_base.get(&(false, idx(k))));
                    }
                }
                H::Sampler => {}
            }
        }
        (read, stored)
    }

    pub fn no_program(&mut self, addr: u64, why: impl FnOnce() -> String) {
        *self.stats.skipped.entry("no program").or_insert(0) += 1;
        if continuous() && self.stats.left_out_logged.len() < 96 && self.stats.left_out_logged.insert((addr, 2, "no program")) {
            crate::info!("native exec: left out at walk flip {}: a dispatch of the program at {addr:#x} (no program): {}", self.flips, why());
        }
    }

    /// A label or CP data write: performed in the mirror, its values the
    /// executor's promises; its page stays guest memory's (labels share
    /// pages with the CPU's frame data, and waits read the promises).
    /// The fast clears a write of [b, e) makes (main's `meta_reach`, without
    /// its sharing of a block between images): an op after the write for
    /// each surface whose metadata it reaches (`known`: a fill's value; a
    /// fill must cover a block's first dword).
    fn fast_clears(&mut self, b: u64, e: u64, known: Option<u32>, writer: u64) {
        if self.metas.is_empty() || e <= b {
            return;
        }
        // (Most writes reach no surface's metadata: the blocks holding any looked up first.)
        let (b0, b1) = (b >> 16, (e - 1) >> 16);
        if b1 - b0 < 64 && (b0..=b1).all(|k| !self.meta_blocks.contains(&k)) {
            return;
        }
        let fill = known.is_some();
        let mut hits: Vec<(u64, crate::gpu::images::ImageKey, [u32; 2], u128)> = Vec::new();
        for (&m, &(k, c)) in self.metas.range(..b).rev().take(8) {
            if let Some(per) = crate::gpu::images::meta_layer_bytes(&k) {
                let mask = layers_reached(m, per, k.layers, b, e, fill);
                if mask != 0 {
                    hits.push((m, k, c, mask));
                }
            }
        }
        for (&m, &(k, c)) in self.metas.range(b..e) {
            match crate::gpu::images::meta_layer_bytes(&k) {
                Some(per) => {
                    let mask = layers_reached(m, per, k.layers, b, e, fill);
                    if mask != 0 {
                        hits.push((m, k, c, mask));
                    }
                }
                None if !fill || m + 4 <= e => hits.push((m, k, c, 0)),
                None => {}
            }
        }
        for (meta, key, clear, layers) in hits {
            if key.base == trace_target().0 && trace_target_on(self.flips) {
                crate::info!("native exec: trace target at flip {}: a fast clear of {:#x} {}x{}x{} {:?} by a write of [{b:#x}, {e:#x}) (metadata {meta:#x}, clear words {:#x} {:#x}, the fill's value {known:?}, layers {layers:#x}, writer {writer:016x})", self.flips, key.base, key.width, key.height, key.layers, key.format, clear[0], clear[1]);
            }
            self.ops.push(Op::FastClear(Box::new(FastClearOp { key, meta, clear, known, layers, writer })));
            self.stats.fast_clears += 1;
        }
    }

    /// A write or fill of [b, b + n) that reaches an image's base: an op the
    /// executor decides on with its images (`Run::image_fill`).
    fn image_fills(&mut self, b: u64, n: u64, value: Option<u32>, writer: u64) {
        {
            let t = trace_target().0;
            if t != 0 && b <= t && t < b.saturating_add(n) && trace_target_on(self.flips) {
                crate::info!("native exec: trace target at flip {}: a write or fill of [{b:#x}, +{n:#x}) over its base (value {value:?}, writer {writer:016x})", self.flips);
            }
        }
        if n >= 4096 && self.image_bases.range(b..b.saturating_add(n)).next().is_some() {
            self.ops.push(Op::ImageFill { base: b, len: n, value, writer, color: None });
        }
    }

    fn cp_write(&mut self, addr: u64, data: Vec<u32>, wd: bool) {
        let (first, n) = (data.first().copied(), data.len() as u64);
        mark_touch(addr, addr + 4 * data.len() as u64);
        gc_note(self.queue, "write", 0, &[(addr, 4 * data.len() as u64, true)]);
        if alone() {
            note_writers(&[(addr, 4 * data.len() as u64)], self.queue);
        }
        self.ops.push(Op::Write { addr, data, wd });
        self.stats.writes += 1;
        self.fast_clears(addr, addr + 4 * n, first, 0);
    }

    /// A CP effect the walk met (its packet's payload).
    /// The packets walked from here run under the COND_EXEC word at `a`
    /// (None: no longer): the CP skips them when it holds zero, which the
    /// executor reads from its mirror when it runs them (conditional
    /// rendering), as main reads guest memory when it runs them.
    pub fn cond(&mut self, a: Option<u64>) {
        self.cond = a.map(|x| x & !3);
        if a.is_some() {
            self.conds += 1;
        }
        if let (Some(x), true) = (self.cond, self.active()) {
            if in_span(x, 4) {
                let mut ups = Vec::new();
                self.take(x, 4, false, 0, &mut ups);
                self.upload(ups);
            }
        }
    }

    pub fn effect(&mut self, opc: u32, p: &[u32]) {
        if !self.active() {
            return;
        }
        if self.cond.is_some() {
            self.cond_effects += 1;
        }
        let w = |k: usize| p.get(k).copied().unwrap_or(0);
        let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
        match opc {
            op::RELEASE_MEM => {
                let data_sel = (w(1) >> 29) & 7;
                let a = a64(w(2) & !3, w(3));
                let data = a64(w(4), w(5));
                match data_sel {
                    1 => self.cp_write(a, vec![data as u32], false),
                    2 => self.cp_write(a, vec![data as u32, (data >> 32) as u32], false),
                    3 | 4 => self.stats.timestamps += 1,
                    _ => {}
                }
                // (Alone mode: the label, timestamp and interrupt for guest memory and the title.)
                if alone() {
                    let int_sel = (w(1) >> 24) & 7;
                    static RM_LOGGED: AtomicU64 = AtomicU64::new(0);
                    if RM_LOGGED.fetch_add(1, Ordering::Relaxed) < 40 {
                        crate::info!("native exec: alone mode: RELEASE_MEM at walk flip {} queue {:#x}: int_sel {int_sel}, data_sel {data_sel}, address {a:#x}, data {data:#x}, context {:#x}", self.flips, self.queue, w(6));
                    }
                    let interrupt = (int_sel != 0 && int_sel != 3).then_some(w(6));
                    let data_v = match data_sel {
                        1 => vec![data as u32],
                        2 => vec![data as u32, (data >> 32) as u32],
                        _ => Vec::new(),
                    };
                    let ts = matches!(data_sel, 3 | 4);
                    if !data_v.is_empty() || ts || interrupt.is_some() {
                        gc_note(self.queue, "label", 0, &[(a, 4 * data_v.len().max(2) as u64, true)]);
                        self.ops.push(Op::Guest(Box::new(GuestOp { addr: a, data: data_v, timestamp: ts, interrupt, flip: None, copy: None, lod: None })));
                    }
                }
            }
            op::WRITE_DATA => {
                let c = w(0);
                let dst = (c >> 8) & 0xF;
                let no_incr = (c >> 16) & 1 != 0;
                if matches!(dst, 1 | 2 | 5) && p.len() > 3 {
                    let vals = if no_incr { vec![*p.last().unwrap()] } else { p[3..].to_vec() };
                    let guest = alone().then(|| vals.clone());
                    self.cp_write(a64(w(1), w(2)), vals, true);
                    if let Some(data) = guest {
                        self.ops.push(Op::Guest(Box::new(GuestOp { addr: a64(w(1), w(2)), data, timestamp: false, interrupt: None, flip: None, copy: None, lod: None })));
                    }
                } else {
                    *self.stats.other.entry(opc).or_insert(0) += 1;
                }
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                let c = w(0);
                if (c >> 4) & 3 != 1 {
                    self.stats.reg_waits += 1;
                    return;
                }
                let wide = opc == op::WAIT_REG_MEM64;
                let (reference, mask) = if wide { (a64(w(3), w(4)), a64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
                let addr = a64(w(1), w(2));
                // (The stretch before the wait taken at its start; the commands after the wait get
                // their own, after it: what the CPU writes before releasing the wait.)
                if merged_takes() {
                    self.flush_takes();
                }
                gc_note(self.queue, "wait", 0, &[(addr, if wide { 8 } else { 4 }, false)]);
                self.ops.push(Op::Wait { addr, wide, func: c & 7, reference, mask, epoch: self.flips_sent, walk: guest_value(addr, wide), sub: Some((self.queue, self.sub_index)) });
                // (The commands after the wait: what the CPU wrote before releasing it, if it did
                // before the walk read its label just now, `take_stamp_sub`.)
                self.take_stamp = LOOK_CLOCK.load(Ordering::SeqCst);
                if merged_takes() {
                    self.stretch_start = self.ops.len();
                }
                self.stats.waits += 1;
                // (Every frame drawn too, the executor applying each at its wait: taken as the walk
                // found them, the blocks the intro's CPU fills after submitting their readers made
                // its pictures between checks a flat grey in three runs of four, 2026-11-28.)
                let snap_now = snaps_on() && !exec_takes() && if continuous() { snaps_every() && self.active() } else { self.exact && hold_frame() };
                if snap_now {
                    WATCHER.get_or_init(|| {
                        std::thread::Builder::new().name("native-snaps".into()).spawn(watch).expect("snapshot watcher");
                    });
                    let k = SNAP_NEXT.fetch_add(1, Ordering::Relaxed);
                    // (`DS_NATIVE_EXEC_GATE_MET=1`: a wait whose label is set already at the walk
                    // taken only once main's command processor has begun its submission: else
                    // the watcher takes it at once, and the work after it reads what the walk
                    // read. Waits not met at the walk keep their label's moment.)
                    let walk_value = guest_value(addr, wide);
                    let met_at_walk = walk_value.is_some_and(|v| compare(c & 7, v & mask, reference & mask));
                    let cp = (gate_met() && met_at_walk).then_some((self.queue, self.sub_index));
                    let mut g = SNAPS.lock();
                    g.insert(k, Snap { addr, wide, func: c & 7, reference, mask, created: Instant::now(), walk_value, spans: Vec::new(), seen: HashSet::new(), walk_hash: Vec::new(), copied: HashMap::new(), taking: false, done: false, cp, label: true, max_range: u64::MAX, own_spans: Vec::new(), own_seen: HashSet::new(), own_force: Vec::new(), own_force_seen: HashSet::new(), own_merge: Vec::new(), own_merge_seen: HashSet::new(), merged: Vec::new(), late: false, ww_epoch: super::ww::epoch() });
                    while continuous() && g.len() > SNAPS_MAX {
                        g.pop_first();
                        self.stats.snaps_dropped += 1;
                    }
                    drop(g);
                    self.snap_of.insert(self.queue, k);
                    self.ops.push(Op::SnapMark(k));
                }
            }
            op::DMA_DATA => {
                let (c1, c6) = (w(0), w(5));
                let src_sel = (c1 >> 29) & 3;
                let dst_sel = (c1 >> 20) & 3;
                let bytes = (c6 & 0x03FF_FFFF) as u64;
                let (sas, das, saic, daic) = ((c6 >> 26) & 1 != 0, (c6 >> 27) & 1 != 0, (c6 >> 28) & 1 != 0, (c6 >> 29) & 1 != 0);
                let (src, dst) = (a64(w(1), w(2)), a64(w(3), w(4)));
                if bytes == 0 {
                    return;
                }
                if dst_sel != 0 || das || daic || saic || bytes & 3 != 0 || !in_span(dst, bytes) {
                    *self.stats.other.entry(opc).or_insert(0) += 1;
                    return;
                }
                let mut ups = Vec::new();
                match src_sel {
                    2 => {
                        self.take(dst, bytes, true, 0, &mut ups);
                        self.upload(ups);
                        mark_touch(dst, dst + bytes);
                        if alone() {
                            note_writers(&[(dst, bytes)], self.queue);
                        }
                        gc_note(self.queue, "fill", 0, &[(dst, bytes, true)]);
                        self.ops.push(Op::Fill { addr: dst, bytes, value: src as u32 });
                        if alone() && bytes <= 64 {
                            alone_dma_log("fill", dst, bytes, src);
                            self.ops.push(Op::Guest(Box::new(GuestOp { addr: dst, data: vec![src as u32; (bytes / 4) as usize], timestamp: false, interrupt: None, flip: None, copy: None, lod: None })));
                        }
                        self.stats.fills += 1;
                        self.fast_clears(dst, dst + bytes, Some(src as u32), 0);
                        self.image_fills(dst, bytes, Some(src as u32), 0);
                    }
                    0 | 3 if !sas && in_span(src, bytes) && bytes <= 32 << 20 => {
                        self.take(src, bytes, false, 0, &mut ups);
                        self.take(dst, bytes, true, 0, &mut ups);
                        self.upload(ups);
                        mark_touch(src, src + bytes);
                        mark_touch(dst, dst + bytes);
                        if alone() {
                            note_writers(&[(dst, bytes)], self.queue);
                        }
                        gc_note(self.queue, "copy", 0, &[(src, bytes, false), (dst, bytes, true)]);
                        self.ops.push(Op::Copy { src, dst, bytes });
                        // (Alone mode: the copy's destination written back from the executor's
                        // results at the next effect, `Run::guest`: the engine's readback helper
                        // copies GPU results for the CPU so, ~21 KiB a flip. Copies of 64 bytes or
                        // less were made in guest memory from a source the GPU had written in the
                        // mirror only, larger ones not at all.)
                        if alone() {
                            alone_dma_log("copy", dst, bytes, src);
                        }
                        self.stats.copies += 1;
                        self.fast_clears(dst, dst + bytes, None, 1);
                        self.image_fills(dst, bytes, None, 1);
                    }
                    _ => *self.stats.other.entry(opc).or_insert(0) += 1,
                }
            }
            op::ACQUIRE_MEM | op::EVENT_WRITE => {
                self.ops.push(Op::Barrier);
                let ev = if opc == op::EVENT_WRITE { w(0) & 0x3F } else { 0x100 };
                *self.stats.events.entry(ev).or_insert(0) += 1;
                EVENTS[if ev == 0x100 { 64 } else { ev as usize & 63 }].fetch_add(1, Ordering::Relaxed);
            }
            // (Alone mode: COPY_DATA into memory, as main's command processor makes it: a value
            // from guest memory, an immediate or the GPU clock, once the work before it is done.)
            op::COPY_DATA if alone() => {
                let c = w(0);
                let (src, dst, wide) = (c & 0xF, (c >> 8) & 0xF, (c >> 16) & 1 != 0);
                let (src_v, dst_a) = (a64(w(1), w(2)), a64(w(3), w(4)));
                let n = if wide { 8 } else { 4 };
                static CD_LOGGED: AtomicU64 = AtomicU64::new(0);
                if CD_LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                    crate::info!("native exec: alone mode: COPY_DATA at walk flip {}: source {src} {src_v:#x}, destination {dst} {dst_a:#x}, {n} bytes", self.flips);
                }
                if matches!(dst, 1 | 2 | 5) {
                    let g = match src {
                        1 | 2 => Some(GuestOp { addr: dst_a, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: Some((src_v, n)), lod: None }),
                        5 => Some(GuestOp { addr: dst_a, data: if wide { vec![src_v as u32, (src_v >> 32) as u32] } else { vec![src_v as u32] }, timestamp: false, interrupt: None, flip: None, copy: None, lod: None }),
                        9 => Some(GuestOp { addr: dst_a, data: Vec::new(), timestamp: true, interrupt: None, flip: None, copy: None, lod: None }),
                        _ => None,
                    };
                    if let Some(g) = g {
                        self.ops.push(Op::Guest(Box::new(g)));
                    }
                } else {
                    *self.stats.other.entry(opc).or_insert(0) += 1;
                }
            }
            _ => {
                if alone() {
                    static OTHER_LOGGED: AtomicU64 = AtomicU64::new(0);
                    if OTHER_LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                        crate::info!("native exec: alone mode: an effect left out at walk flip {}: opcode {opc:#x}, {} payload words", self.flips, p.len());
                    }
                }
                *self.stats.other.entry(opc).or_insert(0) += 1
            }
        }
    }

    /// Alone mode: the title's GetLodStats (private packet 10: buffer, size, flags), made once the
    /// work before it is done (`GuestDone::Lod`).
    pub fn lod_stats(&mut self, args: &[u32]) {
        if !alone() || args.len() < 4 {
            return;
        }
        let buf = args[0] as u64 | (args[1] as u64) << 32;
        self.ops.push(Op::Guest(Box::new(GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: None, lod: Some((buf, args[2] as u64, args[3])) })));
    }

    pub fn flip(&mut self, buffer: Option<u64>, tag: u64, args: Option<(i32, i32, i64)>) {
        gc_flip(self.flips);
        if trace_target().0 != 0 {
            let mut g = TRACE_TARGET_SUM.lock();
            if !g.is_empty() {
                let parts: Vec<String> = g.iter().map(|e| format!("#{} vs {:016x} ps {:016x} CB_BLEND {:#x} mask {:#x}: {} draws", e.5, e.0, e.1, e.2, e.3, e.4)).collect();
                crate::info!("native exec: trace target, the frame ending at flip {}: draws into it by program: {}", self.flips + 1, parts.join("; "));
                g.clear();
            }
            TRACE_TARGET_SEQ.store(0, Ordering::Relaxed);
        }
        self.flips += 1;
        WALK_FLIP.store(self.flips, Ordering::Relaxed);
        if self.flips % 1000 == 0 && self.stats.take_ranges > 0 {
            crate::info!("native exec: the walk's take ranges by walk flip {}: {} met, {} of them met again in their stretch and not listed again ({:.1}%, DS_NATIVE_TAKE_DEDUPE)", self.flips, self.stats.take_ranges, self.stats.take_ranges_again, 100.0 * self.stats.take_ranges_again as f64 / self.stats.take_ranges as f64);
        }
        let mark = WINDOW_MARK_WALK.lock().take();
        if let Some(n) = mark {
            use super::shadow::{SEND_BLOCKED_NS, SUBMIT_N, SUBMIT_NS};
            let now = [SUBMIT_NS.load(Ordering::Relaxed), SUBMIT_N.load(Ordering::Relaxed), self.stats.ns, self.flips, SEND_BLOCKED_NS.load(Ordering::Relaxed), self.stats.draws, self.stats.draws_joined];
            let p = self.stats.window_prev;
            let fl = now[3].saturating_sub(p[3]).max(1) as f64;
            let secs = self.stats.window_at.map_or(0.0, |t| t.elapsed().as_secs_f64());
            let d = |i: usize| now[i].saturating_sub(p[i]) as f64;
            crate::info!("native exec: window \"{n}\" at walk flip {}: the walk since the last mark: {} flips in {secs:.1} s ({:.1} a second), the walk {:.1} ms a flip over {:.1} submissions (the title blocked handing them over {:.1}), its commands {:.1} ms a flip; draws {:.0} a flip, {:.0} of them joined to the draw before them as one more record", self.flips, d(3), d(3) / secs.max(1e-9), d(0) / 1e6 / fl, d(1) / fl, d(4) / 1e6 / fl, d(2) / 1e6 / fl, d(5) / fl, d(6) / fl);
            self.stats.window_prev = now;
            self.stats.window_at = Some(Instant::now());
        }
        let req = TRACE_TARGET_REQ.swap(0, Ordering::Relaxed);
        if req != 0 {
            TRACE_TARGET_ASKED_FROM.store(self.flips + 1, Ordering::Relaxed);
            TRACE_TARGET_LINES.store(0, Ordering::Relaxed);
            TRACE_TARGET_ASKED.store(req, Ordering::Relaxed);
            crate::info!("native exec: trace target {req:#x} from the walk's flip {}", self.flips + 1);
        }
        super::ww::new_epoch(self.flips);
        if own_ww() {
            self.rule.own_now = Pages::default();
            self.rule.own_now_bytes = Pages::default();
        }
        if continuous() {
            self.snap_of.clear();
        }
        // (Every frame drawn: sitting out frames while memory is short, then rejoining with what
        // the rule knew of the mirror forgotten (its uploads were dropped) and a sync.)
        if continuous() {
            let now = EXEC_PAUSED.load(Ordering::Relaxed);
            if now && !self.paused {
                self.paused = true;
                self.snap_of.clear();
                SNAPS.lock().clear();
                self.exact = false;
                self.compare_next = false;
                self.check_due = None;
                crate::info!("native exec: from flip {} the executor sits out frames for memory", self.flips);
            } else if !now && self.paused {
                self.paused = false;
                self.rule.forget_all();
                self.resync_now = true;
                crate::info!("native exec: at flip {} the executor rejoins with a sync", self.flips);
            }
            if self.paused {
                return;
            }
        }
        if self.active() {
            if FLIPLOG_REQ.swap(false, Ordering::Relaxed) {
                FLIPLOG_AT.store(self.flips + 1, Ordering::Relaxed);
                crate::info!("native flip-log: asked for: from the title's flip {} for 40 flips", self.flips + 1);
            }
            if fliplog_from() > 0 {
                FLIPLOG_ON.store(self.flips >= fliplog_from() && self.flips < fliplog_from() + 40, Ordering::Relaxed);
            }
            if batch_census() && self.flips % 600 == 0 && self.stats.bc[0] > 0 {
                let s = &mut self.stats;
                let mut v: Vec<((u64, u64), [u64; 5])> = s.bc_pairs.drain().collect();
                v.sort_by(|a, b| b.1[0].cmp(&a.1[0]));
                let top: Vec<String> = v.iter().take(12).map(|((a, b), c)| format!("{a:016x}/{b:016x} {} (user {:.1} and record {:.1} words, images the same {}%, images and buffers {}%)", c[0], c[1] as f64 / c[0] as f64, c[2] as f64 / c[0] as f64, 100 * c[3] / c[0], 100 * c[4] / c[0])).collect();
                let b = s.bc;
                crate::info!("native exec: batch census over the last 600 flips: {} draws, {} the same state as the draw before in its stretch ({} runs; by length 2, 3-4, 5-8, 9-16, 17-64, 65+: {:?}); of those, user words differing 0, 1, 2, 3-4, 5-8, 9+: {:?}, record words alike: {:?}; images the same {}, buffer ranges {}, loads {}, all three {}; loads one delta on {}; indirect {} (arguments one stride on {}); the most by programs: {}", b[0], b[1], b[2], s.bc_runs, s.bc_user, s.bc_rec, b[3], b[4], b[5], b[9], b[6], b[8], b[7], top.join("; "));
                (s.bc, s.bc_runs, s.bc_user, s.bc_rec) = ([0; 10], [0; 6], [0; 6], [0; 6]);
            }
            // (Every frame drawn, every 600 flips: what the walk leaves out, and the taint's roots.)
            if continuous() && self.flips % 600 == 0 {
                let sk: Vec<String> = self.stats.skipped.iter().map(|(k, n)| format!("{k} {n}")).collect();
                let ds: Vec<String> = self.stats.draw_skips.iter().map(|(k, n)| format!("{k} {n}")).collect();
                crate::info!("native exec: the walk at flip {}: left out so far: {}; the draws by why: {}; tainted pages {}, images {}; tainted programs by their root: {}", self.flips, if sk.is_empty() { "nothing".to_string() } else { sk.join(", ") }, if ds.is_empty() { "none".to_string() } else { ds.join(", ") }, self.rule.tainted.len(), self.rule.tainted_bases.len(), self.taint_report());
            }
            // (The title's side of the flip: its walk's time since the last flip, by part.)
            if FLIPLOG_ON.load(Ordering::Relaxed) {
                use super::shadow::{SUBMIT_LOCK_NS, SUBMIT_N, SUBMIT_NS};
                let s = &self.stats;
                let now = [s.ns, s.ns_ranges, s.ns_take, s.ns_upload, s.ns_snap, s.ns_own, s.ns_fill, s.ns_take_draws, s.ns_upload_draws, s.ns_send, SUBMIT_NS.load(Ordering::Relaxed), SUBMIT_LOCK_NS.load(Ordering::Relaxed), SUBMIT_N.load(Ordering::Relaxed)];
                let p = s.fliplog_prev;
                let d = |i: usize| now[i].saturating_sub(p[i]) as f64 / 1e6;
                let ago = s.fliplog_at.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
                crate::info!(
                    "native flip-log: title flip {} walked: since the last flip ({ago:.1} ms ago) the walk's hook {:.1} ms over {} submissions (waiting for its lock {:.1}); the front's commands {:.1} (ranges {:.1}, rule {:.1}, copies {:.1}, snapshots {:.1}, own loads {:.1}, fills {:.1}, draws' rule {:.1}, draws' copies {:.1}), sends {:.1}; the title blocked handing submissions to the walk {:.1} ms in all so far",
                    self.flips,
                    d(10),
                    now[12].saturating_sub(p[12]),
                    d(11),
                    d(0),
                    d(1),
                    d(2),
                    d(3),
                    d(4),
                    d(5),
                    d(6),
                    d(7),
                    d(8),
                    d(9),
                    super::shadow::SEND_BLOCKED_NS.load(Ordering::Relaxed) as f64 / 1e6
                );
                let parts = [WALK_WW_NS.load(Ordering::Relaxed), WALK_WW_N.load(Ordering::Relaxed), WALK_HASH_NS.load(Ordering::Relaxed), WALK_HASH_PAGES.load(Ordering::Relaxed), WALK_OWN_NS.load(Ordering::Relaxed), WALK_HASH_SMALL.load(Ordering::Relaxed), WALK_HASH_MARKED.load(Ordering::Relaxed), WALK_SPANS_NS.load(Ordering::Relaxed), WALK_SCAN_NS.load(Ordering::Relaxed), WALK_SCAN_PAGES.load(Ordering::Relaxed), WALK_JUDGE_NS.load(Ordering::Relaxed)];
                let pp = self.stats.fliplog_parts;
                let dp = |i: usize| parts[i].saturating_sub(pp[i]);
                crate::info!("native flip-log: title flip {} the rule's parts: write-watch looks {:.1} ms ({} of them), pages hashed {:.1} ms ({} pages: {} of small spans, {} marked written, the rest never hashed), own pages {:.1} ms; the spans worked out {:.1} ms, large spans' pages looked at one by one {:.1} ms ({} pages), hashes judged {:.1} ms", self.flips, dp(0) as f64 / 1e6, dp(1), dp(2) as f64 / 1e6, dp(3), dp(5), dp(6), dp(4) as f64 / 1e6, dp(7) as f64 / 1e6, dp(8) as f64 / 1e6, dp(9), dp(10) as f64 / 1e6);
                if let Some(m) = WALK_MARKED_OWNERS.lock().take() {
                    let names: HashMap<u8, String> = crate::engine::allocators().into_iter().map(|a| (a.id, a.name)).collect();
                    let mut v: Vec<(u8, u64)> = m.into_iter().collect();
                    v.sort_by(|a, b| b.1.cmp(&a.1));
                    let top: Vec<String> = v.iter().take(6).map(|(o, n)| format!("{} {n}", names.get(o).cloned().unwrap_or_else(|| format!("owner {o}")))).collect();
                    crate::info!("native flip-log: title flip {} marked pages hashed by allocator: {}", self.flips, top.join(", "));
                }
                self.stats.fliplog_parts = parts;
                self.stats.fliplog_prev = now;
                self.stats.fliplog_at = Some(Instant::now());
            }
            if continuous() {
                let t0 = Instant::now();
                let done0 = EXEC_FLIPS_DONE.load(Ordering::Relaxed);
                let mut waited = false;
                while self.flips_sent > EXEC_FLIPS_DONE.load(Ordering::Relaxed) + lag_flips() && t0.elapsed() < LAG_WAIT_MAX && !EXEC_STOP.load(Ordering::Relaxed) && !EXEC_STARVED.load(Ordering::Relaxed) && !EXEC_PAUSED.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_micros(200));
                    waited = true;
                }
                if FLIPLOG_ON.load(Ordering::Relaxed) {
                    let done = EXEC_FLIPS_DONE.load(Ordering::Relaxed);
                    let why = if !waited {
                        "no wait"
                    } else if self.flips_sent <= done + lag_flips() {
                        "caught up"
                    } else if EXEC_STARVED.load(Ordering::Relaxed) {
                        "the executor starved"
                    } else if EXEC_PAUSED.load(Ordering::Relaxed) {
                        "the executor paused"
                    } else {
                        "the limit"
                    };
                    crate::info!("native flip-log: title flip {}: {} sent, {} done ({} before), waited {:.1} ms, ended by {why}; this submission's ops so far {} ({} flips among them)", self.flips, self.flips_sent, done, done0, t0.elapsed().as_secs_f64() * 1e3, self.ops.len(), flips_of(self.ops.iter()));
                }
                if waited {
                    self.stats.lag_waits += 1;
                    self.stats.lag_wait += t0.elapsed();
                    if t0.elapsed() >= Duration::from_millis(50) {
                        self.stats.long_lag_waits += 1;
                        if self.stats.long_lag_waits <= 40 {
                            crate::info!("native exec: the title waited {:.0} ms at flip {} for the executor (done {} of {} sent)", t0.elapsed().as_secs_f64() * 1e3, self.flips, EXEC_FLIPS_DONE.load(Ordering::Relaxed), self.flips_sent);
                        }
                    }
                    if t0.elapsed() >= LAG_WAIT_MAX {
                        self.stats.lag_timeouts += 1;
                    }
                }
            }
            self.ops.push(Op::Flip(buffer, tag));
            if alone() {
                if let Some((h, i, arg)) = args {
                    let st = &super::shadow::FLIP_STAMPS;
                    let hand = [super::shadow::CUR_HAND_NS.load(Ordering::Acquire), st[0].swap(0, Ordering::Relaxed), st[1].swap(0, Ordering::Relaxed), super::shadow::hand_clock_ns()];
                    self.ops.push(Op::Guest(Box::new(GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: Some((h, i, arg, tag, hand)), copy: None, lod: None })));
                }
            }
            self.flips_sent += 1;
        }
        if self.exact && hold_frame() && !continuous() {
            self.release_due = true;
        }
        if self.resync {
            // (Behind after a missed reply: no hold until that reply comes, then a sync.)
            let answered = !matches!(self.pending.as_ref().map(|r| r.try_recv()), Some(Err(TryRecvError::Empty)));
            if answered && self.pending.take().is_some() {
                self.resync_now = true;
                crate::info!("native exec: the missed reply came at flip {}; this flip syncs", self.flips);
            }
        }
        // (Every frame drawn: the first sync at the first flip drawn, `DS_NATIVE_EXEC_CHECK_FROM`;
        // at the next multiple of the checks' interval its frames until then were drawn unsynced,
        // ~300 flat pictures in the window with checks every 600. A second sync right after the
        // first check, which fills the executor's images from main's, did not keep the intro's
        // pictures right: NATIVE-TRIED.md 2026-11-28.)
        // (And the warm-up sync, 30 flips after the first check: the images made since the first
        // sync, which found none to fill, filled from main's.)
        // (`DS_NATIVE_EXEC_SYNC_ON_BAD=<n>`, diagnosis with `DS_NATIVE_EXEC_HOLD_CHECKS=1`: up to n
        // syncs, each when the comparison first sees a picture go wrong after right ones, and a held
        // check of the frame after it: what one frame drawn from main's state gets wrong there.)
        // (The control command `native sync <k>`: a sync at the next flip, then a drift check k
        // flips after it, its frame compared with main's: what the executor's own frames get wrong
        // from main's state, the state it carries from frame to frame included.)
        if continuous() && self.checks >= 2 && self.pending.is_none() && DRIFT_AT.load(Ordering::Relaxed) == 0 && DRIFT_REQ.swap(false, Ordering::Relaxed) {
            DRIFT_AT.store(self.flips + 1, Ordering::Relaxed);
            crate::info!("native exec: asked for: a drift check of the frame ending at flip {}, no sync before it", self.flips + 2);
        }
        let req = SYNC_REQ.swap(0, Ordering::Relaxed);
        if req > 0 && continuous() && self.checks >= 2 && self.pending.is_none() {
            self.resync_now = true;
            DRIFT_AT.store(self.flips + req.max(2), Ordering::Relaxed);
            crate::info!("native exec: asked for: a sync at flip {} and a drift check of the frame ending at flip {}", self.flips + 1, self.flips + req.max(2) + 1);
        } else if req > 0 {
            crate::info!("native exec: a sync asked for at flip {} not made (checks {}, a reply pending {})", self.flips, self.checks, self.pending.is_some());
        }
        if NAN_ONSET.swap(0, Ordering::Relaxed) != 0 && continuous() && self.checks >= 2 && self.pending.is_none() && !self.compare_next {
            self.compare_next = true;
            self.exact = true;
            self.stats.drift_checks += 1;
            crate::info!("native exec: the NaN watch's drift check: the frame ending at flip {}", self.flips + 1);
            return;
        }
        let at = DRIFT_AT.load(Ordering::Relaxed);
        if at > 0 && self.flips >= at && !self.compare_next && !self.resync_now && self.pending.is_none() {
            DRIFT_AT.store(0, Ordering::Relaxed);
            self.compare_next = true;
            self.exact = true;
            self.stats.drift_checks += 1;
            crate::info!("native exec: the drift check asked for: the frame ending at flip {}", self.flips + 1);
            return;
        }
        if continuous() && self.checks >= 2 && self.pending.is_none() && SYNC_ONSETS.load(Ordering::Relaxed) < sync_on_bad() && self.flips >= drift_on_bad_from() && super::compare::BAD_ONSET.swap(0, Ordering::Relaxed) != 0 {
            let n = SYNC_ONSETS.fetch_add(1, Ordering::Relaxed) + 1;
            // (`DS_NATIVE_EXEC_SYNC_ON_BAD_ALT=1`: onsets alternate between a sync and a drift
            // check: the onset after a sync is where the executor's own frames since it went
            // wrong.)
            if sync_on_bad_alt() && n % 2 == 0 {
                crate::info!("native exec: the comparison saw a picture go wrong: a drift check of the frame ending at flip {} ({n} of {})", self.flips + 1, sync_on_bad());
                self.compare_next = true;
                self.exact = true;
                self.stats.drift_checks += 1;
                return;
            }
            crate::info!("native exec: the comparison saw a picture go wrong: a sync at flip {} and a held check of the frame after it ({n} of {})", self.flips + 1, sync_on_bad());
            self.resync_now = true;
        }
        let first = continuous() && (self.checks == 0 || (self.checks == if hold_checks() { 2 } else { 1 } && self.flips >= check_from() + 30));
        if !alone() && self.pending.is_none() && self.flips >= check_from() && (first || self.flips % check_every() == 0 || std::mem::take(&mut self.resync_now)) {
            self.check_due = Some(false);
        } else if std::mem::take(&mut self.compare_next) {
            self.check_due = Some(true);
        } else if continuous() && self.checks >= 2 && self.pending.is_none() && self.flips >= check_from() && (self.flips + 1) % check_every() > 1 && ((drift() > 1 && self.flips % drift() == 0) || (ONSET_CHECKS.load(Ordering::Relaxed) < drift_on_bad() && super::compare::BAD_ONSET.swap(0, Ordering::Relaxed) != 0 && self.flips >= drift_on_bad_from() && {
            // (`DS_NATIVE_EXEC_DRIFT_ON_BAD=<n>`: a drift check when the comparison first sees a
            // picture go wrong after right ones: what went wrong since the last hold, a few flips.)
            let n = ONSET_CHECKS.fetch_add(1, Ordering::Relaxed) + 1;
            crate::info!("native exec: the comparison saw a picture go wrong: a drift check at flip {} ({n} of {})", self.flips + 1, drift_on_bad());
            true
        })) {
            // (A drift check: the frame ending at the next flip walked exactly and compared with
            // no sync before it, the executor's state its own since the last hold.)
            self.compare_next = true;
            self.exact = true;
            self.stats.drift_checks += 1;
        }
    }

    /// The held check (at a submission after a flip): main's queues finish,
    /// then the executor drains, compares the frame since the last sync when
    /// `compare`, and syncs.
    fn hold_check(&mut self, compare: bool) {
        if self.dead {
            return;
        }
        self.checks += 1;
        let n = self.checks;
        let t0 = Instant::now();
        for q in crate::gpu::queue_ids() {
            crate::gpu::enqueue(q, Vec::new(), Some(crate::gpu::Ctl::Finish));
        }
        let mut idle = false;
        while t0.elapsed() < Duration::from_secs(5) && !crate::gpu::shutting_down() {
            if crate::gpu::queues_idle() {
                idle = true;
                break;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        if !idle {
            crate::warn!("native exec: check {n} at flip {} not taken: main's queues did not go idle within 5 s", self.flips);
            return;
        }
        let main_ms = t0.elapsed().as_secs_f64() * 1e3;
        let written = self.rule.written.intervals();
        let sync = self.rule.own.intervals();
        let taint_line = if compare { self.taint_report() } else { String::new() };
        self.rule.origin_chunks.clear();
        self.rule.origin_bases.clear();
        self.rule.taint_root.clear();
        let (reply, rx) = sync_channel(1);
        let req = CheckReq { compare, written, log: self.rule.log.clone(), inputs: std::mem::take(&mut self.rule.inputs), synced: if compare { std::mem::take(&mut self.rule.synced) } else { HashMap::new() }, sync, tainted: std::mem::take(&mut self.rule.tainted), tainted_bases: std::mem::take(&mut self.rule.tainted_bases), deadline: Instant::now() + check_wait().saturating_sub(Duration::from_secs(5)), reply };
        if !self.send(Msg::Check(Box::new(req))) {
            return;
        }
        let wait = check_wait();
        match rx.recv_timeout(wait) {
            Ok(rep) => {
                if self.resync && !compare && rep.synced {
                    self.resync = false;
                    crate::info!("native exec: sync {n} at flip {}: the executor caught up; checks go on", self.flips);
                }
                crate::info!("native exec: {} {n} at flip {} (held {:.0} ms, main's queues idle after {main_ms:.0} ms): {}", if compare { "check" } else { "sync" }, self.flips, t0.elapsed().as_secs_f64() * 1e3, rep.text);
                for p in &rep.dropped_pages {
                    self.rule.forget(*p);
                }
                if rep.synced {
                    // Every page the executor owned now holds guest memory's bytes: owned no
                    // more, its hash that of those bytes (a later change uploads it again).
                    // (Owned pages become hashed ones: their count per MiB stays.)
                    // (The hash that of the bytes the executor copied (0, a later readable hash
                    // unlike it, for a page it could not): one guest memory changed since is
                    // uploaded again where the next walk meets it.)
                    self.rule.synced.clear();
                    let (mut owned, mut moved) = (0u64, 0u64);
                    for (s0, e0) in std::mem::take(&mut self.rule.own).intervals() {
                        for p in s0..e0 {
                            let a = p << 12;
                            let h = rep.sync_hashes.get(&p).copied().unwrap_or(0);
                            owned += 1;
                            if h != 0 && readable(a, PAGE) && page_hash(a) != h {
                                moved += 1;
                            }
                            self.rule.hashes.insert(p, h);
                            self.rule.synced.insert(p, h);
                        }
                    }
                    if moved > 0 {
                        crate::info!("native exec: {} {n}: {moved} of the {owned} pages the executor's work wrote changed in guest memory after it copied them (uploaded where the next walk meets them)", if compare { "check" } else { "sync" });
                    }
                    self.rule.written = Pages::default();
                    self.rule.written_bytes = Pages::default();
                    self.rule.log.clear();
                    self.rule.memo.clear();
                    self.compare_next = !compare && hold_checks();
                    self.exact = !compare && hold_checks();
                    // (A checked frame's copy dumps stand only with its draws': a frame without
                    // draws into the traced depth leaves none behind.)
                    if self.exact && !self.dumps_done && trace_depth() != 0 {
                        if let Some(dir) = crate::run_dir() {
                            let _ = std::fs::remove_dir_all(dir.join("draws"));
                        }
                    }
                    self.frame_ids = crate::engine::allocators().into_iter().filter(|a| a.name.contains("TaggedArena") || a.name.contains("Frame")).map(|a| a.id).collect();
                    note_frame_owners(&crate::engine::allocators().into_iter().filter(|a| content_checked(&a.name)).map(|a| a.id).collect::<Vec<u8>>());
                }
            }
            Err(_) => {
                crate::warn!("native exec: {} {n} at flip {}: no reply from the executor within {} s; nothing held until it comes, then a sync", if compare { "check" } else { "sync" }, self.flips, wait.as_secs());
                self.resync = true;
                self.pending = Some(rx);
                self.compare_next = false;
                self.exact = false;
            }
        }
        if !compare {
            return;
        }
        self.exact = false;
        if self.stats.draw_dumps > 0 {
            self.dumps_done = true;
        }
        // (A frame of the scene: the title screen draws into the same surface.)
        if self.stats.depth_walked > 1000 {
            self.depth_frames += 1;
        }
        crate::info!("native exec: the checked frame's tainted programs by the left-out work their taint started from: {taint_line}");
        let s = std::mem::take(&mut self.stats);
        let fl = check_every() as f64;
        {
            let names: HashMap<u8, String> = crate::engine::allocators().into_iter().map(|a| (a.id, a.name)).collect();
            let mut v: Vec<(Vec<u8>, u64)> = std::mem::take(&mut self.image_census).into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            let total: u64 = v.iter().map(|x| x.1).sum();
            let line: Vec<String> = v
                .iter()
                .take(10)
                .map(|(k, n)| {
                    let set: Vec<String> = k.iter().map(|o| names.get(o).cloned().filter(|x| !x.is_empty()).unwrap_or_else(|| format!("owner {o}"))).collect();
                    format!("[{}] {n}", if set.is_empty() { "samplers or tables only".to_string() } else { set.join(" + ") })
                })
                .collect();
            crate::info!("native exec: the left-out image dispatches of the last {} flips ({total}) by the allocators owning their images: {}", check_every(), line.join(", "));
        }
        let skipped: Vec<String> = s.skipped.iter().map(|(k, v)| format!("{k} {v}")).collect();
        let other: Vec<String> = s.other.iter().map(|(k, v)| format!("{k:#x} {v}")).collect();
        crate::info!("native exec: the last {} flips' COND_EXECs: {} walked, {} CP effects under one that the executor performs anyway (conditional rendering discards draws and dispatches only)", check_every(), self.conds, self.cond_effects);
        {
            let st = &s;
            let fl = check_every() as f64;
            let mut by: Vec<((u64, u64), (u64, u64))> = st.hashed_by.iter().map(|(&k, &v)| (k, v)).collect();
            by.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
            let top: Vec<String> = by.iter().take(8).map(|&((b, sz), (n, calls))| format!("{b:#x}+{:.1} MiB: {:.1} MiB a flip in {:.1} walks a flip (allocator {})", sz as f64 / 1048576.0, n as f64 / 1048576.0 / fl, calls as f64 / fl, crate::engine::owner(b))).collect();
            crate::info!(
                "native exec: the last {} flips' hashing by kind: {:.1} MiB a flip of frame allocators' pages, {:.1} of static ones walked again for a changed sample, {:.1} of other static ones; the write watch marks written {} of {} pages of large hashed ranges ({} queries, {} it could not answer); as the detector: {} spans looked at, {} hashed whole, {:.1} MiB a flip hashed for being written, {:.1} MiB a flip left as unchanged; the largest ranges: {}",
                check_every(),
                (st.hashed_framed * PAGE) as f64 / 1048576.0 / fl,
                (st.hashed_forced * PAGE) as f64 / 1048576.0 / fl,
                (st.hashed_other * PAGE) as f64 / 1048576.0 / fl,
                st.ww_marked,
                st.ww_seen,
                st.ww_probes,
                st.ww_untold,
                st.ww_looks,
                st.ww_fallbacks,
                (st.ww_written * PAGE) as f64 / 1048576.0 / fl,
                (st.ww_unchanged * PAGE) as f64 / 1048576.0 / fl,
                top.join("; ")
            );
            if own_ww() {
                crate::info!("native exec: the last {} flips: {} own pages read from guest memory again for a CPU write ({:.1} ms of looks, {} put off)", check_every(), st.own_cpu, st.ns_own_cpu as f64 / 1e6, st.own_looks_missed);
            }
        }
        if s.held_records > 0 {
            crate::info!("native exec: the checked frame held until its flip: {} records written again, {} of them otherwise than at the walk; {} uploads copied again; {} pages it read changed after the walk (uploaded before its work); {} unwritten parts of pages its work writes uploaded before it; waits' snapshots {} taken, {} never set, {} record words and {} upload bytes from them", s.held_records, s.held_changed, s.held_refreshed, s.held_late_pages, s.held_first, s.snaps_taken, s.snaps_missed, s.snap_words, s.snap_bytes);
        }
        self.conds = 0;
        self.cond_effects = 0;
        crate::info!(
            "native exec: the last {} flips' walk: {} submissions, {} dispatches for the executor ({:.2} ms a flip of rule and copies: ranges {:.2}, rule {:.2}, copies {:.2}, draws' rule {:.2}, draws' copies {:.2}, snapshots {:.2}, own loads {:.2}, clears and fills {:.2}; pages walked a flip {:.0} writable, {:.0} read-only), left out: {}; {} CP writes, {} memory waits ({} register waits), {} fills, {} copies, {} timestamps, ordering events {}, other effects: {}; draws for the executor {}, left out: {}; uploads {} pages ({:.1} MiB a flip), {:.1} MiB a flip hashed, {} ranges capped at {} MiB ({} MiB in the compared frame), {} static pages and {} static ranges not walked again, {} ranges walked again for a changed sample, {} pages unreadable, {} flips the title waited for the executor ({:.0} ms, {} timed out), {} submissions dropped; own pages {} ({:.0} MiB)",
            check_every(),
            s.subs,
            s.dispatches,
            s.ns as f64 / 1e6 / fl,
            s.ns_ranges as f64 / 1e6 / fl,
            s.ns_take as f64 / 1e6 / fl,
            s.ns_upload as f64 / 1e6 / fl,
            s.ns_take_draws as f64 / 1e6 / fl,
            s.ns_upload_draws as f64 / 1e6 / fl,
            s.ns_snap as f64 / 1e6 / fl,
            s.ns_own as f64 / 1e6 / fl,
            s.ns_fill as f64 / 1e6 / fl,
            s.walked_w as f64 / fl,
            s.walked_r as f64 / fl,
            if skipped.is_empty() { "none".to_string() } else { skipped.join(", ") },
            s.writes,
            s.waits,
            s.reg_waits,
            s.fills,
            s.copies,
            s.timestamps,
            s.events.iter().map(|(k, v)| format!("{k:#x} {v}")).collect::<Vec<_>>().join(", "),
            if other.is_empty() { "none".to_string() } else { other.join(", ") },
            s.draws,
            if s.draw_skips.is_empty() { "none".to_string() } else { s.draw_skips.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ") },
            s.upload_pages,
            s.upload_bytes as f64 / 1048576.0 / fl,
            s.hashed as f64 / 1048576.0 / fl,
            s.capped,
            RANGE_CAP >> 20,
            EXACT_CAP >> 20,
            s.kept,
            s.kept_ranges,
            s.sample_walks,
            s.unreadable,
            s.lag_waits,
            s.lag_wait.as_secs_f64() * 1e3,
            s.lag_timeouts,
            s.dropped,
            self.rule.own.count(),
            (self.rule.own.count() * PAGE) as f64 / 1048576.0
        );
    }
}

#[derive(Default)]
struct XStats {
    /// The NaN watch's last 30 totals (`DS_NATIVE_EXEC_NAN_WATCH`).
    nan_hist: VecDeque<u64>,
    /// Traced dispatches whose inputs were read before they ran.
    read_traces: u64,
    /// Traced dispatches whose load words were logged (`DS_NATIVE_EXEC_TRACE_FROM` on).
    load_traces: u64,
    /// Indirect dispatches left out for a group count past 2^24 in the
    /// executor's memory, and traced ones whose count differed from guest
    /// memory's when they ran.
    huge_groups: u64,
    args_unlike: u64,
    /// Indirect draws left out for past 2^28 vertices in the executor's memory.
    huge_draws: u64,
    /// Holds whose stuck queues were described (`check`).
    stuck_reports: u64,
    /// Times the executor stopped taking work with its queues full.
    full_stops: u64,
    /// Ops dropped or discarded while it sat out frames for memory.
    paused_drops: u64,
    /// Every frame drawn: wait snapshots applied, missed (not taken in time), their bytes
    /// uploaded, upload bytes and record words patched from them, the time waited for them.
    snaps_applied: u64,
    snaps_missed: u64,
    snap_bytes: u64,
    snap_patched: u64,
    snap_words: u64,
    /// `exec_takes`: records' load words read from guest memory and changed; takes, the pages they
    /// copied (by the GPU from imports, and from here), and the ranges the write watch could not
    /// tell (copied whole).
    guest_words: u64,
    takes: u64,
    take_looks: u64,
    /// Passed waits that left the takes' floor (`LOOK_CLOCK`): met at the walk or by the executor's
    /// own write of their label; those that raised it.
    waits_quiet: u64,
    waits_floor: u64,
    /// The look thread (`look_thread_on`): windows a take found under way there and waited for,
    /// and the time (ns).
    look_waits: u64,
    look_wait_ns: u64,
    /// Alone mode: waits on a label of the executor's own that passed only on the walk's value, or
    /// only on its own value held past 100 ms after its effect wrote guest memory (`passes`).
    waits_walk_only: u64,
    waits_held_only: u64,
    /// Alone mode, no queue able to go on: waits whose label was read back from the mirror (each
    /// read waits for the GPU to be idle), the time those reads took, and waits not read back as
    /// their label is one the executor's own CP writes set (`step_in_order`).
    mirror_reads: u64,
    t_mirror: Duration,
    mirror_own_skips: u64,
    /// Compute pipelines started on the workers (`Prebuild`), taken from them, and the time the
    /// dispatches waited for them.
    prebuilds: u64,
    prebuilt: u64,
    prebuild_wait: Duration,
    /// Programs the look-ahead met again in a new shape (`cs_shape`), their pipelines begun.
    shape_starts: u64,
    /// The title's objects in a new shape for code dispatched before whose pipelines were begun
    /// at once (`start_new_shapes`), and the pipelines begun.
    shape_ahead: u64,
    shape_ahead_pipes: u64,
    /// Graphics pipelines started on the workers by the look-ahead, taken from them at their
    /// draw, and the draws' time waiting for them (`Prebuild`).
    gfx_prebuilds: u64,
    gfx_prebuilt: u64,
    gfx_prebuild_wait: Duration,
    /// The time the graphics pipelines made at their draw took (the executor's thread).
    gfx_inline: Duration,
    /// The compute pipelines made on the executor's thread and their time, and the waits of 0.1 ms
    /// or more for the workers' (compute, graphics): `explain_frame`'s split.
    cs_inline: Duration,
    cs_inline_n: u64,
    cs_waits: u64,
    /// Dispatches and draws served by their general form while their variant was made in the
    /// background (`general_on`).
    general_uses: u64,
    general_uses_gfx: u64,
    /// Of them, by a dynamic form (`general_of`'s `DYN_FORM`): dispatches and draws.
    dyn_uses: [u64; 2],
    /// Dispatches made alone while their program's batched pipeline was made (`batch_later`).
    batch_later: u64,
    gfx_waits: u64,
    /// `Run::miss_ahead`: its scans of the queued ops, the pipelines it started on the workers,
    /// and its time.
    miss_scans: u64,
    miss_started: u64,
    miss_time: Duration,
    /// Kept variants started at the executor's start (`Run::start_prep`).
    prep_started: u64,
    /// `DS_NATIVE_ORDER_WATCH=<consumer hash>,<producer hash>` (diagnosis): the producer's runs,
    /// those counted at the consumer's last run, the consumer's runs without a producer run
    /// between, and the last passed wait of each queue (`order_watch`).
    ow_prod: u64,
    ow_seen: u64,
    ow_early: u64,
    last_wait_why: HashMap<u32, String>,
    /// `chunk_us`: command buffers handed to the GPU early.
    chunk_flushes: u64,
    /// `DS_NATIVE_ALONE_TAKE_CHECK`: takes checked, pages compared, pages that differed, and of
    /// those: marked by the write watch at the take, marked after it, marked by neither.
    take_checks: u64,
    /// `DS_NATIVE_ALONE_CHANNEL_WATCH`: a watched image's blue went past 50.
    chan_bad: bool,
    /// `DS_NATIVE_ALONE_LOADS_WATCH`: the flip last logged.
    loads_watch_flip: u64,
    /// `exec_takes`: records' load words copied from the mirror (GPU-written pages).
    mirror_words: u64,
    check_pages: u64,
    check_differ: u64,
    check_at_take: u64,
    check_after: u64,
    check_unmarked: u64,
    take_gpu_pages: u64,
    take_cpu_pages: u64,
    /// A take's pages still all zeros since their commit, their mirror filled with zeros
    /// (`ww::zero_take`).
    take_zero_pages: u64,
    /// A take's pages from here not filled with zeros: the write watch could not tell, the OS
    /// marks them written now, GPU results pending, no zero mark.
    zero_rej: [u64; 4],
    /// `DS_NATIVE_ZERO_WHY=1`: the pages left out for having no zero mark, by what last changed it
    /// (`ww::zero_why`).
    zero_nomark: [u64; 21],
    /// `DS_NATIVE_ZERO_AUDIT=1`: the pages read at the decision, those holding data written since
    /// the look, and those holding data the zero marks missed.
    zero_audit: [u64; 3],
    take_untold: u64,
    snap_wait: Duration,
    /// Snapshots not taken within `SNAP_WAIT` at their marks, and those the executor copied
    /// itself at its mark (the watcher had not begun them).
    snap_timeouts: u64,
    snaps_by_executor: u64,
    /// Late snapshots logged (`snap_apply`).
    late_logged: u64,
    /// Images cleared by zero fills or stores over their memory, and the
    /// fills that covered one with other data or with no span known
    /// (`image_fill`).
    fill_clears: u64,
    fill_not_zero: u64,
    fill_no_span: u64,
    /// Fills whose image's span came from its T# (`Run::image_span`): main had no record of it.
    fill_own_span: u64,
    /// Fill kernels' fills over images they cover whose texels would not all be alike, or whose
    /// format has no exact clear (`image_fill_color`): left as they were.
    fill_uneven: u64,
    /// Fill kernels' strided elements written into the texels they reach (`strided_texels`).
    fill_strided: u64,
    /// Fast clears applied, and those not: no image of the surface yet, the
    /// metadata unread, not one code, a code not interpreted (`fast_clear`).
    fc_applied: u64,
    fc_no_image: u64,
    fc_unread: u64,
    fc_mixed: u64,
    fc_other: u64,
    dispatches: u64,
    no_pipe: u64,
    pipes: u64,
    compile: Duration,
    errors: u64,
    forced: u64,
    /// Waits passed on guest memory's value (the title's CPU's labels).
    guest_passes: u64,
    /// Dispatches left out for views or samplers that could not be made.
    no_views: u64,
    /// The thread's time by op: uploads (and their bytes), and of
    /// dispatches the placing of their records (the mirror's claims), the
    /// making of their views, the recording of the dispatch.
    t_upload: Duration,
    upload_ops: u64,
    t_place: Duration,
    t_views: Duration,
    t_record: Duration,
    t_other: Duration,
    /// Draws run, their pipelines made and failed, draws without one, their time.
    draws: u64,
    gfx_pipes: u64,
    gfx_failed: u64,
    draws_no_pipe: u64,
    t_draws: Duration,
    busy: Duration,
    lag_max: usize,
    /// The thread's time with every queue empty, and with work left that no
    /// queue could run; the times a queue began to wait, by why: another
    /// queue's label, a CPU label before a later flip arrived, a CPU label
    /// guest memory did not satisfy.
    idle: Duration,
    blocked: Duration,
    waits_cross: u64,
    waits_flip: u64,
    waits_cpu: u64,
    /// The thread's time by kind of op (`OP_KINDS`), and the snapshots' applying before ops
    /// (`snap_apply`: a mark's wait and upload, the patches of uploads and records).
    t_kinds: [Duration; 16],
    /// `take_owners`: the takes by the engine allocator owning their pages: looks, looks that
    /// found pages written, pages copied, pages read, pages a take with no look would copy, looks
    /// of a window looked at before in the same flip, and of those the ones finding writes.
    take_by_owner: HashMap<(u8, u8), [u64; 7]>,
    /// The gathers' pages since the last report: summed over the gathers, and each flip's
    /// distinct ones summed.
    gath_sum: u64,
    gath_union: u64,
    /// `gather_owners`: the gathers' pages by owner since the window's last report, and the flip
    /// of that report.
    gath_owners: HashMap<u8, u64>,
    gath_owners_flip: u64,
    /// The flips' parts summed since the window's last report (`FLIP_PART_NAMES`), and the flips.
    flip_parts: [Duration; 11],
    flip_parts_n: u64,
    /// Armed windows (`arm_on`): looks passed over, windows armed, arms that failed, armed windows
    /// found no longer all armed (a CPU write or a disarm), windows disarmed at a switch-off, pages
    /// a look right after arming found written.
    looks_passed: u64,
    arms: u64,
    /// Arming rounds the time budget cut short (`arm_budget`), and the most windows a round armed.
    arm_cut: u64,
    arm_round_max: u64,
    arm_fails: u64,
    arms_lost: u64,
    disarms: u64,
    arm_brakes: u64,
    /// `arm_census`: the faults by owner and by faulting instruction since the last report.
    arm_fault_owner: HashMap<u8, u64>,
    arm_fault_rip: HashMap<u64, u64>,
    /// `DS_NATIVE_WB_OWNERS=1`: the gathers' touched pages by engine allocator over the census
    /// flips since the last report (a list longer than its copy scaled from its first pages), each
    /// gather's (pages, the owner of most of them), the census flips and gathers.
    wbc_owner: HashMap<u8, f64>,
    wbc_sizes: Vec<(u32, u8)>,
    /// The census's gathers in order (its tag, the list's count, the pages read, the three
    /// largest owners among them, the four programs whose written ranges hold most of them), for
    /// `gather_seq_report` at a window's mark.
    wbc_seq: Vec<(u64, u32, u32, Vec<(u8, u32)>, Vec<(u64, u32)>)>,
    /// The census flip's writers by gather (`(flip << 8) | the gather's index in its flip` ->
    /// (program, first page, end page) of each dispatch's or draw's written range), matched with
    /// the gather's pages at its drain.
    wbc_writers: HashMap<u64, Vec<(u64, u64, u64)>>,
    /// The flip and its next gather's index, for `wbc_writers`.
    wbc_idx: (u64, u64),
    /// `DS_NATIVE_CLEAR_READS`: the flip of the last report.
    clear_reads_flip: u64,
    wbc_flips: u64,
    /// `arm_census`: the most faults in one round (16 flips) since the last report.
    arm_fault_peak: u64,
    arm_late_pages: u64,
    /// Takes' copies that put pending labels back (`Run::pending_labels`).
    label_overlays: u64,
    /// Records' loads read again from guest memory, and those passed over (`loads_changed`).
    loads_kept: u64,
    loads_skipped: u64,
    /// Records whose loads needed nothing at their command, their pages checked by range (`loads_foot`).
    loads_clean: u64,
    /// Pages stamped as landed (`Run::stamp_landed`): [from the gathers' records (`landed_exact`),
    /// by range].
    landed_pages: [u64; 2],
    /// `late_words_on`: loads whose words changed after the walk read them, by engine allocator:
    /// [changed, a write-back landed, the CPU's seen by a look since (their page copied by a take
    /// after the hand-over), the CPU's after the last look, unexplained (none of those: a GPU
    /// landing the stamps missed)]; and the lines logged.
    late_by_owner: HashMap<u8, [u64; 5]>,
    late_words_logged: u64,
    late_unexplained_logged: u64,
    /// `gpu_loads_check`: commands with GPU loads, those sampled, loads compared, the same, the
    /// mirror holding guest memory's later words, other; passed over on GPU-written pages and
    /// outside the span; by program [compared, later, other]; lines logged.
    gl_cmds: u64,
    gl_sampled: u64,
    gl_loads: u64,
    gl_same: u64,
    gl_newer: u64,
    gl_other: u64,
    gl_passed_gpu: u64,
    gl_passed_out: u64,
    gl_by_prog: HashMap<u64, [u64; 3]>,
    gl_logged: u64,
    /// `gpu_loads_check`: record words changed since the walk under commands with GPU loads, by
    /// program, and lines logged (`Run::gl_words`).
    gl_words: u64,
    gl_words_by_prog: HashMap<u64, u64>,
    gl_words_logged: u64,
    /// `DS_NATIVE_TAKE_OWNERS=1`: each page's last copy as a blind take would make it (the look
    /// clock then): the pages a take copying what its commands read, with no look, would copy.
    blind_clock: HashMap<u64, u64>,
    /// `take_owners`: each window's flip of its last look.
    look_frame: HashMap<u64, u64>,
    /// Submissions ended since the last flip (`take_owners`: where in its frame a take falls).
    subs_in_frame: u64,
    /// The ops' time by queue: the first 8 queues met, in the order met (`run_op`), for whether
    /// the queues' recording could go on threads of their own.
    t_queues: [Duration; 8],
    t_queue_ids: [u32; 8],
    t_queue_n: usize,
    t_snap_apply: Duration,
    /// Of it, at the snapshots' marks (`snap_apply`'s copy and application).
    t_snap_marks: Duration,
    /// Image fills and fast clears predicted (`predict`), their checks done, those found wrong,
    /// and checks skipped (no probe slot).
    /// Pipelines' time in the translator (of `compile`), and the flip the last was made at.
    translate: Duration,
    last_pipe_flip: u64,
    /// Every frame drawn: waits at flips for the frame `FRAMES_IN_FLIGHT` back to be done, and
    /// ops of 30 ms or more.
    t_frame_wait: Duration,
    long_ops: u64,
    slow_pipes: u64,
    /// Exact write-backs: effects held to a gather point, and points forced by a blocked executor.
    held_acts: u64,
    forced_points: u64,
    /// `native syncups`: drains, those at the limit, their time, uploads read again, and the copies
    /// that needed none (no page of theirs written by GPU work since the last drain).
    sync_skipped: u64,
    /// Drains left out: the pages the GPU wrote since the last held their results in guest
    /// memory already (`Run::needs_drain`).
    drains_landed: u64,
    sync_drains: u64,
    /// Imports: gathers recorded before a copy from imported guest memory, and the snapshots' pages
    /// copied from it.
    import_gathers: u64,
    snap_import_pages: u64,
    /// Lanes: copies from imported guest memory that waited for the other lane's gather of their
    /// pages (`copies_after_gathers`).
    lane_gath_waits: u64,
    sync_late: u64,
    t_sync: Duration,
    sync_rereads: u64,
    /// Every frame drawn: the draws' time by part (the pipeline's key and lookup, the programs'
    /// records placed and their images made ready, the targets' views, the recording), and when
    /// the last long op past the first 40 was logged (one every 5 s after them).
    draw_parts: [Duration; 4],
    /// The takes' parts (`Run::take_op`): the windows due, the looks, the pages listed and
    /// stamped, the copies recorded.
    take_parts: [Duration; 4],
    last_long_log: Option<Instant>,
    /// `DS_NATIVE_EXEC_FLIPLOG`: busy, idle and snapshot-wait time at the last flip logged.
    fliplog_last: (Duration, Duration, Duration),
    /// The ops that failed, by the start of their error (every frame drawn: in the time report).
    errors_by: BTreeMap<String, u64>,
    /// Every frame drawn: handles' T#s read again when the work ran (`redo_tsharps`), those left
    /// as the walk read them (a page under the snapshot unchanged since), those changed (made
    /// again), changed to no format the executor knows, and those the local heap had no room for.
    tsharp_checked: u64,
    tsharp_bad_walk: u64,
    /// Programs reported with a T# of no known format (`note_null_tsharps`).
    null_reported: HashSet<u64>,
    tsharp_walk: u64,
    tsharp_same: u64,
    tsharp_redone: u64,
    tsharp_bad: u64,
    tsharp_full: u64,
    /// Every frame drawn: the flip of the last eviction round (`evict_unused`).
    last_evict: u64,
    evict_rounds: u64,
    /// Every frame drawn: the mirror's pages proposed for giving back and unbound (`mirror_trim`),
    /// and the flip of the last proposal.
    mirror_proposed: u64,
    mirror_unbound: u64,
    /// The mirror's pages kept at their release for GPU results guest memory does not hold yet.
    mirror_kept_gpu: u64,
    last_mirror_trim: u64,
    last_image_census: u64,
    /// Sitting out frames for memory: what it holds given back once (images, snapshots).
    released_for_pause: bool,
    fill_predicted: u64,
    clear_predicted: u64,
    probes_checked: u64,
    mispredicts: u64,
    probes_skipped: u64,
}

/// The executor thread's state.
struct Run {
    /// Alone mode: the small ranges dispatches wrote since the last command processor effect,
    /// written back to guest memory at the next (`guest`).
    wb_pending: Vec<(u64, u64)>,
    /// Alone mode: each queue's submissions run to their end (`alone_wait_writes`).
    alone_ends: HashMap<u32, u64>,
    /// Exact write-backs: work that may have stored since the last gather.
    gather_due: bool,
    /// Exact write-backs: the effects held to the next gather point (`guest_point`).
    held: Vec<GuestDone>,
    /// `native syncups`: the pages GPU work wrote since the last drain (`drain_guest`): an upload
    /// or a wait's snapshot drains first only when its pages meet them.
    gpu_dirty: Pages,
    /// The same since the last gather: a copy from imported guest memory needs a gather before it
    /// only when its pages meet them (`imports`).
    dirty_gather: Pages,
    /// The pages each gather since the guest thread's last done one wrote back (its timeline
    /// value), and their union: GPU work's results not yet in guest memory (`mirror_split`).
    gather_pending: VecDeque<(u64, Pages)>,
    pending_union: Pages,
    /// Lanes (`Exec::lanes_active`): the pages each lane's work wrote since the last gather, and per
    /// gather in flight (its guest value) each lane's pages with the lane's value at its point. A
    /// copy from imported guest memory into the mirror on one lane waits for the other lane's gather
    /// of its pages (the gather's stores into guest memory, its reads of the mirror): with the
    /// lanes' join (`DS_NATIVE_LANES_JOIN`) lane 0's work no longer waits for lane 1's at a guest
    /// point, and lane 1's never waited for lane 0's (`copies_after_gathers`).
    dirty_by_lane: [Pages; 2],
    gath_lanes: VecDeque<(u64, [Pages; 2], [u64; 2])>,
    /// The pages GPU fills and copies wrote since the last drain: no store marks there, so they
    /// reach guest memory by the range write-backs (the guest thread), not the gather: uploads
    /// over them take the drained way.
    dma_dirty: Pages,
    /// Alone mode's guest memory imported into the executor's device (`DS_NATIVE_ALONE_IMPORTS=1`
    /// with exact write-backs): the gather stores into it, the uploads copy from it.
    imports: Option<super::imports::Imports>,
    /// `exec_takes`: a bit a page of the map window, set once the page has been copied into the
    /// mirror by a take (before, every page a command names is copied once).
    known: Vec<u64>,
    /// The takes' floor: `LOOK_CLOCK` at the last passed wait.
    look_floor: u64,
    /// Alone mode: each label dword the executor's CP writes set, and the timeline value of the
    /// command buffer that wrote it: its effect (`Op::Guest`) writes guest memory once the guest
    /// thread is past that value (`GUEST_V_DONE`), and from then guest memory decides a wait on it
    /// (`passes`).
    label_due: crate::gpu::fx::Map<u64, u64>,
    /// Alone mode: the CP's label writes not yet in guest memory, by address: (the value of the
    /// command buffer that wrote it, the dword). A take copying a page from guest memory (staging or
    /// an import) puts these back over its copy: the copy put a label's old value back over the
    /// mirror's GPU-written one until the guest thread wrote it, and work after it then read the old
    /// label (the courtyard's floor tiles went missing once the takes ran sooner, NATIVE-FINDINGS.md
    /// 2026-12-01). Delivered entries are dropped as it grows.
    pending_labels: BTreeMap<u64, (u64, u32)>,
    /// Lanes (NATIVE-DESIGN.md 7m step d): each label dword's last release, by lane and that
    /// lane's value carrying it; and each 64 KiB window of the mirror the takes copied into, by
    /// lane and value (`lane_wait`'s order across the lanes).
    label_rel: crate::gpu::fx::Map<u64, (u8, u64)>,
    win_copy: crate::gpu::fx::Map<u64, (u8, u64)>,
    /// The pages this flip's gathers wrote back (`gath_union`).
    gath_flip: Pages,
    /// Armed windows (`arm_on`): each take window's back-off level (`ARM_QUIET_FLIPS`; its quiet
    /// flip and its arming in `Looks`), the owners armed (refreshed every 8 rounds), the rounds so
    /// far, whether it was on at the last flip.
    win_level: Vec<u8>,
    /// The host's answered faults at the last round, and the flip arming waits for after a brake.
    arm_faults_seen: u64,
    arm_pause_until: u64,
    /// The arming brake's disarms to do (pieces of armed windows, the next last), `disarm_some`.
    disarm_q: Vec<(u64, u64)>,
    arm_targets: [bool; 256],
    arm_rounds: u64,
    /// `DS_NATIVE_GPU_PRIVATE`: the engine allocators named (by ID), the flip they were read at
    /// (0: not yet), and the held MiBs as last written to the GPU's map (`Run::private_flip`).
    private_ids: [bool; 256],
    private_ids_at: u64,
    private_mibs: Vec<u64>,
    /// `gpu_private_watch`: the MiBs armed against any access through the host.
    private_armed: Vec<u64>,
    /// `clear_hold`: the clears' ranges (`clear_learn`: by their first byte, the largest size, the
    /// flips they were cleared at, the last, their engine owner), the GPU-type allocators (by ID,
    /// read with `private_ids`), `CLEAR_HELD_READS` at the last `private_flip`, the executor's
    /// draws at the last flip, the flips of steady play (500 draws or more, light ones in it
    /// counted apart) and whether the holds were on at the last flip.
    clear_ranges: HashMap<u64, (u64, u32, u64, u8)>,
    clear_gpu_ids: [bool; 256],
    clear_reads_seen: u64,
    clear_draws_at: u64,
    clear_play: u64,
    clear_light: u64,
    clear_open: bool,
    arm_was_on: bool,
    /// `arm_cpu_on` at the last arming round.
    arm_cpu_was: bool,
    /// Each page of the window the takes copied: the look clock of its last copy (`loads_changed`),
    /// in chunks of `COPY_CHUNK` pages made as copies reach them (a map lookup a load cost more than
    /// the reads it saved, run -224248).
    copied_at: Vec<Option<Box<[u64]>>>,
    /// The look clock at which the GPU's write-backs last landed in each 64 KiB block of the window
    /// (`stamp_landed`; made at its first use).
    landed_at: Vec<u64>,
    /// `landed_exact`: the look clock at which a write-back last landed on each page of the window,
    /// in chunks of `COPY_CHUNK` pages made as landings reach them (`landed_at` then holds each
    /// block's latest, checked first, `landed_after`).
    landed_pg: Vec<Option<Box<[u64]>>>,
    /// `landed_exact`: the range write-backs' pages in the window by the timeline value of their
    /// guest point, stamped once the guest thread passed it (`settle_gathers`).
    ranges_pending: VecDeque<(u64, Pages)>,
    /// The A/B phase under way: the switch changes seen, and the flip, the GPU's busy time and the
    /// executor's at its start.
    ab_phase: (u64, u64, u64, Duration),
    /// `chunk_us`: when the command buffer being recorded was first seen by the op loop.
    chunk_t: Option<Tick>,
    /// Each queued op's arrival order (the walk's, across queues), parallel
    /// to `queues`, and the next one (`walk_order_on`).
    seqs: BTreeMap<u32, VecDeque<u64>>,
    next_seq: u64,
    /// The executor's order of traced dispatches and draws into the traced
    /// depth surface in the checked frame: (sequence, queue, what).
    order: Vec<(u64, u32, String)>,
    /// Draws into the traced depth surface run in the checked frame, and the
    /// bisection's [low, high, limit, found] (`depth_bisect_on`).
    depth_draws: u64,
    /// The stencil probe ran (`DS_NATIVE_EXEC_STENCIL_PROBE`).
    probed: bool,
    bisect: [u64; 4],
    seq: u64,
    cur_queue: u32,
    ex: Exec,
    queues: BTreeMap<u32, VecDeque<Op>>,
    /// `miss_ahead`: per queue, the arrival order (`seqs`) of the last op it scanned.
    miss_scanned: BTreeMap<u32, u64>,
    /// Dword addresses: the values the executor's CP writes gave them.
    labels: crate::gpu::fx::Map<u64, u32>,
    /// Dword addresses: the queues whose CP writes (run or pending) target
    /// them.
    writers: HashMap<u64, Vec<u32>>,
    /// Addresses whose waits a forced pass let through once: guest memory
    /// may satisfy them too from then on.
    guest_too: HashSet<u64>,
    pipes: crate::gpu::fx::Map<PipeKey, Option<Pipe>>,
    /// Programs seen in streaks of small direct dispatches (`STREAK_BATCH`), by their pipelines'
    /// key: their small dispatches go through a batched pipeline and join runs (`Exec::dispatch`).
    batchable: crate::gpu::fx::Set<(u64, bool, [u32; 3], u32, u64)>,
    /// The last small direct dispatch's pipeline key and how many in a row (other ops but takes
    /// end a streak).
    streak: ((u64, bool, [u32; 3], u32, u64), u32),
    /// Compute pipelines built ahead on worker threads (`Prebuild`), once started.
    prebuild: Option<Prebuild>,
    /// By code address: the program dispatched from it and the forms its dispatches took (wave
    /// size and the variant's classes, four at most), for `start_new_shapes`.
    #[allow(clippy::type_complexity)]
    code_progs: HashMap<u64, (&'static Prog, Vec<(bool, Vec<(usize, rdna::translate::NumClass)>)>)>,
    /// `DS_NATIVE_EXEC_COND_LOG=<n>` (diagnosis): the dispatches and draws under each COND_EXEC
    /// word this flip (`cond_log_tick`).
    cond_seen: HashMap<u64, (u32, u32)>,
    /// Its images, views and samplers (`native_rt::images`).
    img: super::images::Reg,
    /// Graphics pipelines by their key's hash.
    gfx: crate::gpu::fx::Map<u64, Option<::native::exec::GfxPipe>>,
    /// `note_null_tsharps`: each program's last look, by 300 flips.
    null_checked: crate::gpu::fx::Map<u64, u64>,
    /// The last draw's pipeline key and what it was made of (`draw`): the next draw with the same
    /// takes it without hashing them again.
    last_gfx_key: Option<(GfxKeyParts, u64)>,
    /// The last draw's targets and their attachment views (`draw`), and whether the op before
    /// this one was a draw: a draw right after another with the same targets takes their views.
    last_tgt: Option<LastTargets>,
    prev_draw: bool,
    /// The buffers shared records are placed in (`RecRef::into_vec_in`): a draw's two stages.
    rec_bufs: [Vec<u32>; 2],
    /// The ops run so far (`run_op`) and the item run whose dispatch ran last (`dispatch_member`).
    op_n: u64,
    member_tpl: Option<MemberTpl>,
    /// Records the executor is done with (`RecRef::into_vec_in`), sent to be dropped on a thread
    /// of their own (`grave_flush`); `DS_NATIVE_GRAVE=0`: dropped here.
    grave: Vec<std::sync::Arc<super::shadow::PreRec>>,
    grave_tx: Option<std::sync::mpsc::Sender<Vec<std::sync::Arc<super::shadow::PreRec>>>>,
    blocked: HashMap<u32, Instant>,
    flips: u64,
    /// Flips received (in submissions, run or not).
    flips_in: u64,
    /// Labels a wait passed on guest memory after the later flip, no other
    /// queue writing them: the title's CPU's; their waits pass on guest
    /// memory at once from then on (the rings of labels recur).
    cpu_labels: HashSet<u64>,
    /// The flip at which the executor's device was lost: its work dropped
    /// from then on and every check says so (before, the loss was only
    /// counted and the checks read as frames never drained).
    lost: Option<u64>,
    /// The native picture (`present`): 0 not yet decided, 1 shared slots, 2 through host memory, 3
    /// none (native on its own without a presenter of its own).
    share_form: u8,
    /// Shared: the last picture's number, each slot's last picture, the copies not yet known
    /// done (slot, picture, the executor's timeline value, buffer address), the pictures left
    /// out for want of a free slot.
    share_n: u64,
    share_slots: [u64; ::native::exec::SHARE_SLOTS],
    share_skipped: u64,
    /// Diagnosis: shared pictures still to read back after a sync or check (`present_flip`).
    sample_after: u32,
    /// Every frame drawn: each queue's wait snapshot in force (`snap_apply`).
    cur_snap: HashMap<u32, usize>,
    /// Holds (syncs and checks) answered.
    holds: u64,
    /// The totals at the last time report (`report_time`).
    last_rep: Option<TimeRep>,
    /// Every frame drawn: the decisions of image fills and fast clears by (what, writer)
    /// (`predict`), and the probes that check them.
    fill_decisions: HashMap<(crate::gpu::images::ImageKey, u64), bool>,
    clear_decisions: HashMap<(u64, u64), Option<u32>>,
    probe_checks: Vec<ProbeCheck>,
    /// Every frame drawn: the timeline value of each frame's last submission, the oldest first
    /// (`FRAMES_IN_FLIGHT`).
    frame_values: VecDeque<u64>,
    /// A wait for its work timed out (its checkpoints reported once).
    timed_out: bool,
    /// The watched address's last dwords and the lines logged (`watch`).
    watch_last: Option<[u8; 12]>,
    /// Label dwords the executor's CP writes set since the last check: a
    /// label's value from before passes a wait only as the walk saw it.
    fresh: crate::gpu::fx::Set<u64>,
    watch_lines: u64,
    /// Each queue's last passed wait, how it passed (the guard's line).
    last_wait: HashMap<u32, String>,
    /// Queued CP writes by dword address: (walk sequence, queue) (`passes`).
    pending_writes: crate::gpu::fx::Map<u64, BTreeSet<(u64, u32)>>,
    stats: XStats,
    /// `drain_guest`'s cause for its log (`drain_cause`): the site (1 a take's pages, 2 a
    /// snapshot's spans, 3 an upload), the pages asking, of them GPU-written since the last drain,
    /// of those with GPU results not yet in guest memory, DMA-written, the first GPU-written one's
    /// allocator.
    drain_note: Option<[u64; 6]>,
}

impl Run {
    fn take(&mut self, s: Sub) {
        if self.lost.is_some() {
            return;
        }
        for o in &s.ops {
            if let Op::Write { addr, data, .. } = o {
                for k in 0..data.len() as u64 {
                    let v = self.writers.entry(addr + 4 * k).or_default();
                    if !v.contains(&s.queue) {
                        v.push(s.queue);
                    }
                }
            }
        }
        let nf = s.ops.iter().filter(|o| matches!(o, Op::Flip(..))).count() as u64;
        self.flips_in += nf;
        if nf > 0 && FLIPLOG_ON.load(Ordering::Relaxed) {
            crate::info!("native flip-log: executor received a submission of queue {:#x} with {nf} flips ({} ops; {} flips received in all, {} done)", s.queue, s.ops.len(), self.flips_in, self.flips);
        }
        // (Heap indices registered as they arrive: another queue's dispatch may name them before
        // this queue runs, and a sync drops what was not run.)
        let mut ops = Vec::with_capacity(s.ops.len());
        for o in s.ops {
            match o {
                Op::Views(v, smp) => self.img.register(v, smp),
                o => ops.push(o),
            }
        }
        // (A program met for the first time: its dispatch's pipeline started on a worker,
        // `Prebuild`.)
        if prebuild_on() && alone() {
            if CS_NEW_ANY.load(Ordering::Acquire) {
                self.start_new_shapes();
            }
            for o in &ops {
                // (A draw of a pair of stages met for the first time: its pipeline started on a
                // worker, as the dispatches' are; the pair's other states made at their draw.)
                if let Op::Draw(d) = o {
                    if !prebuild_gfx_on() {
                        continue;
                    }
                    let pair = (d.vs.0.id, d.ps.as_ref().map_or(0, |x| x.0.id));
                    if let Some(p) = self.prebuild.as_mut() {
                        if p.last_pair == pair {
                            continue;
                        }
                        p.last_pair = pair;
                        if p.seen_pairs.contains(&pair) {
                            continue;
                        }
                    }
                    let (key, vclasses, pclasses) = self.gfx_key_of(d);
                    let (vspec, pspec) = self.gfx_specs(d, &vclasses, &pclasses);
                    // (Step 2: the pair's general form started first, its variant after it in the
                    // background, `general_on`.)
                    let general = self.gfx_general_of(d, &vclasses, &pclasses).map(|(gk, gv, gp)| (gk, self.gfx_specs(d, &gv, &gp)));
                    if self.prebuild.is_none() {
                        self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
                    }
                    let pb = self.prebuild.as_mut().unwrap();
                    pb.seen_pairs.insert(pair);
                    pb.last_pair = pair;
                    let (first, first_specs, later) = match general {
                        Some((gk, gs)) => (gk, gs, Some((key, (vspec, pspec)))),
                        None => (key, (vspec, pspec), None),
                    };
                    if !self.gfx.contains_key(&first) && pb.begin(PreKey::Gfx(first), 0) {
                        let job = GfxJob { vs: d.vs.0, vspec: first_specs.0, ps: d.ps.as_ref().map(|x| x.0).zip(first_specs.1), desc: d.plan.desc };
                        let _ = pb.tx.send((PreKey::Gfx(first), PreJob::Gfx(Box::new(job))));
                        self.stats.gfx_prebuilds += 1;
                    }
                    if let Some((k, (vs, ps))) = later {
                        if !self.gfx.contains_key(&k) && pb.begin(PreKey::Gfx(k), 3) {
                            let job = GfxJob { vs: d.vs.0, vspec: vs, ps: d.ps.as_ref().map(|x| x.0).zip(ps), desc: d.plan.desc };
                            let _ = pb.tx_prep.send((PreKey::Gfx(k), PreJob::Gfx(Box::new(job))));
                        }
                    }
                    continue;
                }
                if let Op::Dispatch(d) = o {
                    let pid = d.prog.id;
                    // (By shape, not by program: two programs ran as [16, 4, 1] and as [256, 1, 1],
                    // their second shape compiled on the executor's thread when first met, 166 and
                    // 284 ms, runs -032732 and -044452.)
                    let shape = cs_shape(pid, d.wave64, d.local, d.rsrc2);
                    if let Some(p) = self.prebuild.as_mut() {
                        if p.last_shape == shape {
                            continue;
                        }
                        p.last_shape = shape;
                        if p.seen_shapes.contains(&shape) {
                            continue;
                        }
                    }
                    let mut classes = self.image_classes(&d.prog.layout, d.rec.words());
                    variant_entries(d.prog, d.w, d.rec.words(), &d.rec.srcs().formats, d.rec.srcs().lod_counted, &mut classes);
                    let pkey = (pid, d.wave64, d.local, d.rsrc2, class_key(&classes));
                    {
                        let e = self.code_progs.entry(d.rec.code()).or_insert_with(|| (d.prog, Vec::new()));
                        if e.0.id != pid {
                            *e = (d.prog, Vec::new());
                        }
                        if e.1.len() < 4 && !e.1.iter().any(|(w, c)| *w == d.wave64 && *c == classes) {
                            e.1.push((d.wave64, classes.clone()));
                        }
                    }
                    let small = matches!(d.groups, Groups::Direct(g) if g[1] == 1 && g[2] == 1 && g[0] >= 1 && g[0] <= ::native::exec::RUN_SMALL) && d.cond.is_none() && runs_for(d.prog.hash);
                    let batched = small && runs_on() && self.batchable.contains(&pkey);
                    let key = (pkey.0, pkey.1, pkey.2, pkey.3, pkey.4, batched);
                    let spec = self.pipe_spec(d, &classes, batched);
                    // (Step 2: the program's general form started first, its variant after it in the
                    // background, `general_on`.)
                    let gclasses = general_of(d.prog, &classes);
                    let general = (general_on() && gclasses != classes).then(|| ((pkey.0, pkey.1, pkey.2, pkey.3, class_key(&gclasses), batched), self.pipe_spec(d, &gclasses, batched)));
                    if self.prebuild.is_none() {
                        self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
                    }
                    let pb = self.prebuild.as_mut().unwrap();
                    // (A program met before in another shape: its new one noted, the first 40, with
                    // the shapes of the title's objects for its code and when they were made.)
                    if !pb.seen.insert(pid) {
                        self.stats.shape_starts += 1;
                        if self.stats.shape_starts <= 40 {
                            let objs = CS_OBJECTS.lock().as_ref().and_then(|m| m.get(&d.rec.code()).cloned()).unwrap_or_default();
                            let list: Vec<String> = objs.iter().map(|(l, r, f)| format!("{l:?} {r:#x} at title flip {f}")).collect();
                            crate::info!("native exec: program {:016x} met in a new shape at flip {}: group {:?}, RSRC2 {:#x}, wave64 {}: its pipeline begun on a worker; the title's objects for its code {:#x}: {}", d.prog.hash, self.flips, d.local, d.rsrc2, d.wave64, d.rec.code(), if list.is_empty() { "none seen".to_string() } else { list.join(", ") });
                        }
                    }
                    pb.seen_shapes.insert(shape);
                    pb.last_shape = shape;
                    match general {
                        Some((gkey, gspec)) => {
                            if !self.pipes.contains_key(&gkey) && pb.begin(PreKey::Cs(gkey), 0) {
                                let _ = pb.tx.send((PreKey::Cs(gkey), PreJob::Cs(d.prog, gspec)));
                                self.stats.prebuilds += 1;
                            }
                            if !self.pipes.contains_key(&key) && pb.begin(PreKey::Cs(key), 3) {
                                let _ = pb.tx_prep.send((PreKey::Cs(key), PreJob::Cs(d.prog, spec)));
                            }
                        }
                        None => {
                            if !self.pipes.contains_key(&key) && pb.begin(PreKey::Cs(key), 0) {
                                let _ = pb.tx.send((PreKey::Cs(key), PreJob::Cs(d.prog, spec)));
                                self.stats.prebuilds += 1;
                            }
                        }
                    }
                }
            }
        }
        let sq = self.seqs.entry(s.queue).or_default();
        for o in &ops {
            if let Op::Write { addr, data, .. } = o {
                for k in 0..data.len() as u64 {
                    self.pending_writes.entry(addr + 4 * k).or_default().insert((self.next_seq, s.queue));
                }
            }
            sq.push_back(self.next_seq);
            self.next_seq += 1;
        }
        let q = self.queues.entry(s.queue).or_default();
        q.extend(ops);
        let lag: usize = self.queues.values().map(|q| q.len()).sum();
        self.stats.lag_max = self.stats.lag_max.max(lag);
    }

    /// The value the executor's own CP writes gave a label, if they did.
    /// Whether the executor's CP writes set the label since the last check.
    fn is_fresh(&self, addr: u64, wide: bool) -> bool {
        self.fresh.contains(&addr) && (!wide || self.fresh.contains(&(addr + 4)))
    }

    fn wait_value(&self, addr: u64, wide: bool) -> Option<u64> {
        let lo = self.labels.get(&addr).copied();
        let hi = if wide { self.labels.get(&(addr + 4)).copied() } else { Some(0) };
        match (lo, hi) {
            (Some(l), Some(h)) => Some(l as u64 | (h as u64) << 32),
            _ => None,
        }
    }

    /// Whether another queue than `q` writes the label (its producer the
    /// executor runs).
    fn cross(&self, q: u32, addr: u64, wide: bool) -> bool {
        let other = |a: u64| self.writers.get(&a).is_some_and(|v| v.iter().any(|&w| w != q));
        other(addr) || (wide && other(addr + 4))
    }

    /// A wait passes on the executor's own value of its label; a label
    /// another queue writes waits for that producer; one only this queue (a
    /// later reset, say) or no queue writes is the title's CPU's, and guest
    /// memory decides once a flip the title submitted after the wait has
    /// arrived (another queue's producer of a label first met would have been
    /// seen by then: NATIVE-DESIGN.md 7d).
    fn passes(&self, q: u32, o: &Op) -> bool {
        let Op::Wait { addr, wide, func, reference, mask, epoch, walk, sub } = *o else { return true };
        let ok = |v: u64| compare(func, v & mask, reference & mask);
        // (Alone mode: guest memory is the truth: the title's writes, the executor's effects once
        // its GPU passed them, the labels its shaders wrote read back from its mirror; and the
        // executor's own labels written since last read.)
        // (And the label's value when the title submitted the wait: set then, the GPU would have
        // passed it, as main's command processor passes a write it missed. The ~6.25 s frames
        // first put down to its absence, run -120308, were the snapshot marks' 1 s waits,
        // `snap_apply`, run -123509.)
        // (The executor's own value counts only until its effect has written guest memory: from then
        // guest memory holds it, or a later write, the title's reset of a flag among them. The
        // bloom's compute queue waits each frame for a flag (equal to 1) the graphics queue sets
        // after its half-resolution downsample and the title resets: passed on the frame before's
        // own value, the bloom ran on the frame before's filtered half-resolution picture, which
        // holds its own bloom, a loop that ran away in the brightest channel looking at the sky or
        // the flames, the screen blue or red then white, runs -084423, -085037, -092322. Held over
        // 100 ms, the own value passes all the same, should an effect never write guest memory.)
        if alone() {
            let own = self.wait_value(addr, wide).filter(|_| self.is_fresh(addr, wide));
            let done = GUEST_V_DONE.load(Ordering::Acquire);
            let due = |a: u64| self.label_due.get(&a).copied().unwrap_or(0);
            let delivered = done >= due(addr) && (!wide || done >= due(addr + 4));
            let held = self.blocked.get(&q).is_some_and(|t| t.elapsed() > Duration::from_millis(100));
            return walk.is_some_and(ok) || (own.is_some_and(ok) && (!delivered || held)) || guest_value(addr, wide).is_some_and(ok);
        }
        // (Every frame drawn, beside main: a wait main's command processor has gone past (it has
        // begun a later submission of the wait's queue) was met for the console's CP, whoever set
        // its label: it passes here too, once no write to the label queued earlier on another
        // queue is left (that producer's signal). Held on its own value, a label the executor's
        // work had reset and the CPU then set waited out the 2 s fallback (`force`) twice at the
        // opening logo: the window kept one picture ~2 s each time, run -182005.)
        if continuous() {
            if let (Some((mq, idx)), Some(&mine)) = (sub, self.seqs.get(&q).and_then(|v| v.front())) {
                if crate::gpu::queue_counts(mq).is_some_and(|c| c.1 > idx) {
                    let earlier = |a: u64| self.pending_writes.get(&a).is_some_and(|set| set.iter().take_while(|&&(s, _)| s < mine).any(|&(_, q2)| q2 != q));
                    if !(earlier(addr) || (wide && earlier(addr + 4))) {
                        return true;
                    }
                }
            }
        }
        // (Every frame drawn: a label the executor's own work wrote since the sync holds its own
        // state, and the wait passes as the console's CP passes it, on that value alone. Held
        // behind the writes to its label queued earlier in the walk, across frames each queue's
        // wait stood behind writes queued behind another queue's wait (the graphics queue on a
        // flag of queue 0x28's, 0x28 on one of the graphics queue's, ~25 frames of writes queued
        // on each), and nothing ran until a sync dropped 80,000-600,000 ops.)
        if continuous() && self.is_fresh(addr, wide) {
            if let Some(v) = self.wait_value(addr, wide) {
                return ok(v);
            }
        }
        // (Every frame drawn: a label the executor holds no value for since the sync passes on
        // the value the title saw when it submitted the wait. The graphics queue stood on a
        // flag of queue 0x48's that the executor had not written since the sync (the walk's
        // value 1, guest memory's 1), while 0x48 waited for the graphics queue's counter.)
        if continuous() && self.wait_value(addr, wide).is_none() && walk.is_some_and(ok) {
            return true;
        }
        // (A CP write to its label still queued on another queue and earlier in the walk's
        // order is its producer's signal, given before the title submitted this wait (main
        // had often run it by then, so the walk's value passes too): it passes only after that
        // write. In 2-1 the spawn dispatch on queue 0x20 passed its wait on the frame before's
        // value and read indirect arguments whose producer on queue 0x50 had not run.)
        if let Some(&mine) = self.seqs.get(&q).and_then(|v| v.front()) {
            let earlier = |a: u64| self.pending_writes.get(&a).is_some_and(|set| set.iter().take_while(|&&(s, _)| s < mine).any(|&(_, q2)| q2 != q));
            if earlier(addr) || (wide && earlier(addr + 4)) {
                return false;
            }
        }
        // (A value from before the frame, the check's copy of main's at the frame before,
        // passes it only when the walk found the label so too: a label the title resets
        // between frames still held the frame before's signal, and a wait on another queue's
        // signal passed before that queue's work ran. In 2-1 an indirect dispatch read
        // arguments its producer had not yet written and ran the GPU for minutes.)
        if self.wait_value(addr, wide).is_some_and(ok) && (self.is_fresh(addr, wide) || walk.is_some_and(ok)) {
            return true;
        }
        if self.cross(q, addr, wide) {
            if !self.guest_too.contains(&addr) {
                return false;
            }
        } else if self.flips_in <= epoch && !self.cpu_labels.contains(&addr) {
            return false;
        }
        if walk_order_on() && !self.cross(q, addr, wide) {
            if let Some(&mine) = self.seqs.get(&q).and_then(|v| v.front()) {
                for (&q2, v) in &self.seqs {
                    if q2 != q && v.front().is_some_and(|&s2| s2 < mine) && !self.blocked.contains_key(&q2) {
                        return false;
                    }
                }
            }
        }
        guest_value(addr, wide).is_some_and(ok)
    }

    /// `DS_NATIVE_WB_TURN=1`: a wait on a flag the census saw reset, run: what passed it and the
    /// last CP write to the flag the executor ran (its flip and queue), the first 300 logged.
    fn flag_pass_note(&self, q: u32, addr: u64, wide: bool, walk: Option<u64>, epoch: u64) {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) >= 300 {
            return;
        }
        let own = self.wait_value(addr, wide).filter(|_| self.is_fresh(addr, wide));
        let due = self.label_due.get(&addr).copied().unwrap_or(0);
        let done = GUEST_V_DONE.load(Ordering::Acquire);
        let last = FLAG_WRITES.lock().as_ref().and_then(|m| m.get(&addr).copied());
        let other = if self.cross(q, addr, wide) { "another queue writes it" } else { "no other queue writes it" };
        crate::info!("native exec: a wait on flag {addr:#x}, seen reset by the census, run on queue {q:#x} at the executor's flip {} (the walk's {epoch}): the walk's value {walk:x?}, the executor's own {own:x?} (due at {due}, the GPU past {done}), guest memory's {:x?}, {other}; the last CP write to it {last:?} (flip, queue)", self.flips, guest_value(addr, wide));
    }

    /// Runs every queue until each waits or is empty.
    fn step(&mut self) -> bool {
        if continuous() {
            return self.step_in_order();
        }
        let mut any = false;
        let ids: Vec<u32> = self.queues.keys().copied().collect();
        for q in ids {
            loop {
                let Some(o) = self.queues.get(&q).and_then(|v| v.front()) else { break };
                if !self.passes(q, o) {
                    self.note_blocked(q);
                    break;
                }
                self.run_front(q);
                any = true;
            }
        }
        any
    }

    /// Every frame drawn: the queues run in the order the title submitted their
    /// work, the earliest op that can run first, a queue going on only while its
    /// ops come before every other queue's first. Each queue run as far as it could
    /// let the graphics queue run frames ahead on its own labels' earlier values,
    /// and the compute queues' waits for a counter to equal a value then found it
    /// past (0x666 waited for, 0x674 there).
    fn step_in_order(&mut self) -> bool {
        let mut any = false;
        loop {
            if EXEC_STOP.load(Ordering::Relaxed) {
                return any;
            }
            let mut fronts: Vec<(u64, u32)> = self.queues.iter().filter(|(_, v)| !v.is_empty()).map(|(&q, _)| (self.seqs.get(&q).and_then(|v| v.front()).copied().unwrap_or(u64::MAX), q)).collect();
            fronts.sort_unstable();
            let mut chosen = None;
            for &(_, q) in &fronts {
                let pass = self.queues.get(&q).and_then(|v| v.front()).is_some_and(|o| self.passes(q, o));
                if pass {
                    chosen = Some(q);
                    break;
                }
                self.note_blocked(q);
            }
            let Some(q) = chosen else {
                // (Alone mode: a label the queues wait for may need the work submitted so far.)
                if alone() {
                    if exact_wb() && (!self.held.is_empty() || self.gather_due) {
                        let _ = self.guest_point(GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: None, lod: None }, None, true);
                        self.stats.forced_points += 1;
                    }
                    let _ = self.ex.flush();
                    // (A label a shader of the executor's work wrote stays in its mirror: read back
                    // once the GPU is idle and written to guest memory, where main's write-backs
                    // would have put it.)
                    let waits: Vec<(u32, u64, bool, u32, u64, u64)> = fronts
                        .iter()
                        .filter_map(|&(_, q)| match self.queues.get(&q).and_then(|v| v.front()) {
                            Some(&Op::Wait { addr, wide, func, reference, mask, .. }) => Some((q, addr, wide, func, reference, mask)),
                            _ => None,
                        })
                        .collect();
                    let mut fixed = false;
                    for (q, addr, wide, func, reference, mask) in waits {
                        // (Not a label the executor's own CP writes set: their effects write it to
                        // guest memory once the GPU has passed them (`label_due`), and the mirror
                        // keeps the last of them, which the read-back brought over the title's
                        // later reset of the label. The bloom's compute queue waits each frame for
                        // a flag the graphics queue sets to 1 after its half-resolution downsample
                        // and the title resets to 0: read back, the frame before's 1 passed the
                        // wait before the downsample, the bloom ran on the frame before's picture,
                        // which holds its own bloom, and the brightest channel ran away (the sky
                        // blue, the flames red, then white), 40 such frames of the first 176, run
                        // -095008. And each read waits for the GPU to be idle: ~4,000-5,400 a run.)
                        if self.label_due.contains_key(&addr) || (wide && self.label_due.contains_key(&(addr + 4))) {
                            self.stats.mirror_own_skips += 1;
                            continue;
                        }
                        // (And with exact write-backs, only once the queue has waited 500 ms: a
                        // shader's store of a label reaches guest memory through the gather once
                        // the GPU has passed it (the point forced above), so the read-back is a
                        // last resort. Read back at once, the mirror's stale 1 of a flag in the
                        // ring the bloom's flags move through, at an address the executor's CP had
                        // not written yet, passed the bloom's wait early 5 times in -100632, after
                        // the reset the title had made there: its 23 read-backs were all such.)
                        if exact_wb() && self.blocked.get(&q).is_none_or(|t| t.elapsed() < Duration::from_millis(500)) {
                            continue;
                        }
                        let n = if wide { 8 } else { 4 };
                        let mut b = [0u8; 8];
                        let t_read = Instant::now();
                        let read = self.ex.read(addr, &mut b[..n]);
                        self.stats.mirror_reads += 1;
                        self.stats.t_mirror += t_read.elapsed();
                        if read.is_ok() {
                            let v = u64::from_le_bytes(b);
                            if compare(func, v & mask, reference & mask) {
                                let words: Vec<u32> = (0..n / 4).map(|k| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]])).collect();
                                static RB_LOG: AtomicU64 = AtomicU64::new(0);
                                if RB_LOG.fetch_add(1, Ordering::Relaxed) < 24 {
                                    crate::info!("native exec: alone mode: no queue can go on at flip {}: the label at {addr:#x} read back from the mirror, {:x?} (guest memory's {:x?}; function {func}, reference {reference:#x})", self.flips, &words, guest_value(addr, wide));
                                }
                                crate::gpu::cp::native_guest_write(addr, &words);
                                if guest_value(addr, wide).is_some_and(|g| compare(func, g & mask, reference & mask)) {
                                    MIRROR_LABELS.fetch_add(1, Ordering::Relaxed);
                                    fixed = true;
                                }
                            }
                        }
                    }
                    if fixed {
                        continue;
                    }
                    let mut last = ALONE_BLOCK_LOG.lock();
                    if !fronts.is_empty() && last.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
                        *last = Some(Instant::now());
                        let what: Vec<String> = fronts
                            .iter()
                            .filter_map(|&(_, q)| {
                                self.queues.get(&q).and_then(|v| v.front()).map(|o| match o {
                                    Op::Wait { addr, wide, func, reference, mask, .. } => format!("queue {q:#x}: a wait at {addr:#x} (func {func}, reference {reference:#x}, mask {mask:#x}; guest now {:x?}, the executor's {:x?})", guest_value(*addr, *wide), self.wait_value(*addr, *wide)),
                                    _ => format!("queue {q:#x}: op kind {}", OP_KINDS[op_kind(o)]),
                                })
                            })
                            .collect();
                        crate::info!("native exec: alone mode: no queue can go on at flip {} ({} labels read back from the mirror so far, {} reads taking {:.0} ms, {} labels of the executor's own CP writes not read): {}", self.flips, MIRROR_LABELS.load(Ordering::Relaxed), self.stats.mirror_reads, self.stats.t_mirror.as_secs_f64() * 1e3, self.stats.mirror_own_skips, what.join("; "));
                    }
                }
                return any;
            };
            let limit = fronts.iter().filter(|&&(_, x)| x != q).map(|&(s, _)| s).min().unwrap_or(u64::MAX);
            self.run_front(q);
            any = true;
            loop {
                let Some(&next) = self.seqs.get(&q).and_then(|v| v.front()) else { break };
                if next >= limit {
                    break;
                }
                let pass = self.queues.get(&q).and_then(|v| v.front()).is_some_and(|o| self.passes(q, o));
                if !pass {
                    self.note_blocked(q);
                    break;
                }
                self.run_front(q);
            }
        }
    }

    /// A queue whose first op cannot run yet: noted once, with the kind of
    /// wait it is.
    fn note_blocked(&mut self, q: u32) {
        if self.blocked.contains_key(&q) {
            return;
        }
        if let Some(&Op::Wait { addr, wide, epoch, .. }) = self.queues.get(&q).and_then(|v| v.front()) {
            if self.cross(q, addr, wide) {
                self.stats.waits_cross += 1;
            } else if self.flips_in <= epoch {
                self.stats.waits_flip += 1;
            } else {
                self.stats.waits_cpu += 1;
            }
        }
        self.blocked.insert(q, Instant::now());
        if super::shadow::TIMELINE_ON.load(Ordering::Relaxed) {
            if let Some(&Op::Wait { addr, .. }) = self.queues.get(&q).and_then(|v| v.front()) {
                crate::info!("native exec: timeline: queue {q:#x} waits at {addr:#x} (executor flip {})", self.flips);
            }
        }
    }

    /// `DS_NATIVE_PRESENT=1`: the executor's picture of the display buffer at `a`, flipped now,
    /// handed to the window (`present`). Shared where it can be (the slots opened at the first
    /// picture, at its size and format), else read back through host memory.
    fn present_flip(&mut self, a: u64, tag: u64) {
        // (Every frame drawn: none before the fourth hold, the warm-up sync's check. The first
        // sync finds no executor images to fill, those it makes before the warm-up sync start
        // blank: until then the window shows the translated renderer's picture.)
        if continuous() && !alone() && self.holds < if hold_checks() { 4 } else { 2 } {
            return;
        }
        if self.share_form == 3 {
            return;
        }
        if self.share_form == 0 {
            // (Decided at the first flip of a buffer the executor has drawn: its first flip after
            // the sync was of the other one, which it had not, and the host form stayed.)
            if self.img.display_image(a).is_none() {
                return;
            }
            self.share_form = 2;
            let why = if super::own() { String::new() } else { super::present::shared_why_not() };
            if super::own() {
                // (Native on its own: its own presenter, NATIVE-DESIGN.md 7o. Without one the
                // window shows nothing: the host form's pictures need main's presenter.)
                let (w, h, f) = self.img.display_image(a).map(|i| (i.desc.width, i.desc.height, i.desc.format)).unwrap_or_default();
                match self.own_open(w, h, f) {
                    Ok(()) => self.share_form = 1,
                    Err(e) => {
                        crate::error!("native present: no presenter of its own ({e}): the window shows nothing");
                        self.share_form = 3;
                        return;
                    }
                }
            } else if !why.is_empty() {
                crate::info!("native present: pictures through host memory ({why})");
            } else if let Some(img) = self.img.display_image(a) {
                {
                    let (w, h, f) = (img.desc.width, img.desc.height, img.desc.format);
                    match self.ex.share_open(w, h, f) {
                        Ok(handles) => {
                            let hs: Vec<(isize, u64)> = handles.iter().map(|h| (h.handle, h.size)).collect();
                            match super::present::import(self.ex.gpu.device_uuid, w, h, f, &hs) {
                                Ok(()) => {
                                    self.share_form = 1;
                                    let (d, t) = self.ex.timeline_probe();
                                    super::present::set_probe(d, t);
                                }
                                Err(e) => crate::warn!("native present: the shared slots not imported ({e}): pictures through host memory"),
                            }
                        }
                        Err(e) => crate::warn!("native present: no shared slots ({e}): pictures through host memory"),
                    }
                }
            }
        }
        if self.share_form == 2 {
            if let Some((width, height, bgra)) = self.img.picture_at(&mut self.ex, a) {
                super::present::publish(super::present::Picture { addr: a, tag, width, height, px: super::present::Pixels::Host(bgra) });
            }
            return;
        }
        // (A shot: this picture read back as well.)
        if let Some((path, half)) = super::present::take_shot() {
            let t = Instant::now();
            match self.img.picture_at(&mut self.ex, a) {
                Some((width, height, bgra)) => super::present::write_shot(path, width, height, &bgra, half),
                None => super::present::shot_dropped(),
            }
            crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Present, t, || "a test's shot read back on the executor's thread (not the game's work)".to_string());
        }
        // (A slot is free once the window is done with its picture or a newer one: those are
        // taken only once their copies are done, so its own copy is.)
        let consumed = super::present::consumed();
        let free = (0..::native::exec::SHARE_SLOTS).find(|&s| self.share_slots[s] <= consumed);
        let Some(slot) = free else {
            self.share_skipped += 1;
            return;
        };
        // (`DS_NATIVE_PRESENT_WAIT=1`, diagnosis: the executor's work done before each copy, as
        // the host form's readback made it.)
        if present_wait() {
            let _ = self.ex.wait_idle();
        }
        let Some(img) = self.img.display_image(a) else { return };
        // (Native on its own: the pictures' size or format changed, the slots made again.)
        let want = (img.desc.width, img.desc.height, img.desc.format);
        if super::own() && self.ex.share_desc() != Some(want) {
            crate::info!("native present: the pictures now {}x{} {:?}: the slots made again", want.0, want.1, want.2);
            super::present::own_retire();
            if let Err(e) = self.ex.share_close() {
                crate::error!("native present: the slots not closed ({e})");
                return;
            }
            if let Err(e) = self.own_open(want.0, want.1, want.2) {
                crate::error!("native present: the slots not made again ({e}): the window keeps its last picture");
                self.share_form = 3;
                return;
            }
        }
        let Some(img) = self.img.display_image(a) else { return };
        match self.ex.share_copy(img, slot) {
            Ok(v) => {
                self.share_n += 1;
                self.share_slots[slot] = self.share_n;
                if let Some((width, height, _)) = self.ex.share_desc() {
                    super::present::publish(super::present::Picture { addr: a, tag, width, height, px: super::present::Pixels::Slot { slot, n: self.share_n, ready: v } });
                }
                // (Diagnosis: the first six, every 30th and the four after each sync or check read
                // back too: their buffer's content.)
                let after = self.sample_after > 0;
                self.sample_after = self.sample_after.saturating_sub(1);
                if (present_samples() && (self.share_n <= 6 || self.share_n % 600 == 0)) || after {
                    let at = self.img.at_base(a);
                    if let Some((_, _, bgra)) = self.img.picture_at(&mut self.ex, a) {
                        let (mean, dev) = super::present::stats(&bgra);
                        crate::info!("native present: shared picture {} (flip {} of the executor's, buffer {a:#x}{}): mean {mean:.1}/255, deviation {dev:.1}{}; images there: {at}", self.share_n, self.flips, if after { ", after a sync or check" } else { "" }, if dev < 2.0 { " (flat)" } else { "" });
                    }
                }
            }
            Err(e) => {
                crate::warn!("native present: a shared copy failed ({e}): pictures through host memory from here");
                self.share_form = 2;
            }
        }
    }

    /// Native on its own: the pictures' slots of `w`x`h` `f` opened on the executor's device and
    /// given to its own presenter (`present::attach_own`), every slot free.
    fn own_open(&mut self, w: u32, h: u32, f: ash::vk::Format) -> Result<(), String> {
        if w == 0 || h == 0 {
            return Err("no picture".into());
        }
        let slots = self.ex.share_open_local(w, h, f)?;
        let (d, t) = self.ex.timeline_probe();
        super::present::set_probe(d, t);
        if let Err(e) = super::present::attach_own(&self.ex.gpu, t, slots, w, h, f, self.share_n + 1) {
            let _ = self.ex.share_close();
            return Err(e);
        }
        self.share_slots = [0; ::native::exec::SHARE_SLOTS];
        Ok(())
    }

    /// A dispatch's record's load words made current before it runs (`snap_apply`'s).
    fn snap_disp(&mut self, d: &mut Disp) {
        if d.loads_done {
        } else if let Some(si) = d.snap {
            d.loads_done = true;
            let pre = d.rec.pre.clone();
            self.stats.snap_words += snap_patch_rec(&SNAPS.lock(), si, &mut d.rec, &pre.srcs.loads);
        } else if exec_takes() && !d.rec.srcs().loads.is_empty() {
            d.loads_done = true;
            if loads_foot() && self.loads_clean(&d.rec.srcs().loads, d.h) {
                self.stats.loads_clean += 1;
                return;
            }
            let pre = d.rec.pre.clone();
            let (gpu, cpu) = self.mirror_split(&pre.srcs.images, &pre.srcs.loads);
            if late_words_on() {
                self.late_words(d.rec.words(), cpu.as_deref().unwrap_or(&pre.srcs.loads), d.h, d.prog.hash);
            }
            let cpu = self.loads_changed(cpu.as_deref().unwrap_or(&pre.srcs.loads), d.h);
            if gpu_loads_check() > 0 && !d.gpu.is_empty() {
                self.gl_words(d.rec.words(), &cpu, d.prog.hash, &d.gpu);
            }
            self.stats.guest_words += patch_from_guest(&mut d.rec, &cpu, d.prog.hash);
            if loads_watch() == d.prog.hash && self.flips != self.stats.loads_watch_flip {
                self.stats.loads_watch_flip = self.flips;
                self.loads_watch_log(d.rec.words(), &gpu, &cpu);
            }
            d.own_loads.extend(gpu);
        }
    }

    /// Every frame drawn: the wait snapshots (`Snap`) as a held frame's release applies them,
    /// here as the executor reaches them. At a wait's marker its copy (waited for up to
    /// `SNAP_WAIT`) is uploaded and becomes the queue's; the queue's uploads and records after
    /// it take the pages it holds; a flip ends them all (the walk starts afresh each frame).
    fn snap_apply(&mut self, q: u32, o: &mut Op) {
        match o {
            Op::SnapMark(k) => {
                let k = *k;
                if let Some(old) = self.cur_snap.insert(q, k) {
                    SNAPS.lock().remove(&old);
                }
                if alone() && SYNC_UPS.load(Ordering::Relaxed) {
                    let spans = SNAPS.lock().get(&k).map(|s| s.spans.clone()).unwrap_or_default();
                    // (`native coherent` with imports: a span imported guest memory covers whole, no
                    // fill or copy of the GPU's on it since the last drain, reaches the mirror by
                    // the GPU's copy, in its order, after a gather where GPU work wrote it since the
                    // last one: no drain for it. The copy taken here then serves the records' load
                    // words alone, the CPU's words, GPU words still on their way left as they are.)
                    let imported = |r: &Run, p0: u64, p1: u64| COHERENT.load(Ordering::Relaxed) && r.imports.as_ref().is_some_and(|im| im.covering(p0 << 12, (p1 - p0) << 12).is_some()) && !r.dma_dirty.overlaps(p0, p1);
                    let old = spans.iter().any(|&(p0, p1)| self.gpu_dirty.overlaps(p0, p1) && !imported(self, p0, p1));
                    if old {
                        self.settle_gathers();
                    }
                    if old && spans.iter().any(|&(p0, p1)| self.needs_drain(p0, p1) && !imported(self, p0, p1)) {
                        self.drain_cause(2, &spans);
                        self.drain_guest();
                    } else {
                        self.stats.drains_landed += old as u64;
                        if spans.iter().any(|&(p0, p1)| self.dirty_gather.overlaps(p0, p1)) {
                            let empty = GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: None, lod: None };
                            let _ = self.guest_point(empty, None, true);
                            self.stats.import_gathers += 1;
                        }
                        self.stats.sync_skipped += 1;
                    }
                }
                let t0 = Instant::now();
                let mut took = false;
                // (Diagnosis, the flip log: main's command processor's place at the wait's start,
                // its queue's submissions handed over and begun against this one's index, and
                // when the snapshot's moment came.)
                let fliplog = FLIPLOG_ON.load(Ordering::Relaxed);
                let cp0 = if fliplog { SNAPS.lock().get(&k).and_then(|s| s.cp).and_then(|(cq, i)| crate::gpu::queue_counts(cq).map(|c| (c.0, c.1, i))) } else { None };
                let mut met_at: Option<Duration> = None;
                // (Alone mode: how the wait before the mark passed, logged when guest memory does
                // not show its label.)
                let mut unmet = false;
                loop {
                    let mut todo: VecDeque<(usize, Vec<(u64, u64)>)> = VecDeque::new();
                    {
                        let mut g = SNAPS.lock();
                        let Some(sn) = g.get_mut(&k) else { break };
                        if sn.done {
                            break;
                        }
                        // (Being copied by the snapshot thread for longer than `SNAP_TAKING_MAX`:
                        // gone on without it, the work reading the mirror as it is. Waited for
                        // without a limit, the executor stalled for a minute behind a snapshot
                        // thread fallen behind, run -204954.)
                        if sn.taking && t0.elapsed() > SNAP_TAKING_MAX {
                            break;
                        }
                        // (Not begun by the watcher: its label met now or late, or the limit
                        // reached, the executor copies it: what guest memory holds now.)
                        if !sn.taking {
                            // (Alone mode: the executor is the only GPU and the wait before the
                            // mark has passed: now is the label's moment. Waiting for guest memory
                            // to show the label held each frame ~6 s, six 1 s waits on the compute
                            // queues' labels, the executor's thread doing nothing else meanwhile,
                            // its own work ~16 ms a frame, run -123509.)
                            if alone() && sn.label && !snap_met_now(sn) {
                                unmet = true;
                            }
                            let met = alone() || snap_met_now(sn);
                            if met || t0.elapsed() > SNAP_WAIT {
                                sn.taking = true;
                                met_at = Some(t0.elapsed());
                                todo.push_back((k, sn.spans.clone()));
                            }
                        }
                    }
                    if let Some((k2, spans)) = todo.pop_front() {
                        snap_copy(k2, spans, &mut VecDeque::new(), false);
                        took = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_micros(50));
                }
                if took {
                    self.stats.snaps_by_executor += 1;
                }
                if unmet {
                    static UNMET: AtomicU64 = AtomicU64::new(0);
                    if UNMET.fetch_add(1, Ordering::Relaxed) < 16 {
                        let what = SNAPS.lock().get(&k).map(|s| format!("label {:#x} func {} reference {:#x}, at the walk {:x?}", s.addr, s.func, s.reference, s.walk_value)).unwrap_or_default();
                        crate::info!("native exec: alone mode: a wait's snapshot taken at its mark at flip {} with its label not in guest memory (queue {q:#x}: {what}; the wait passed on {})", self.flips, self.last_wait.get(&q).map_or("?", |s| s.as_str()));
                    }
                }
                // (Diagnosis: a snapshot the watcher took late, with the title's flip of the work
                // after it, at most 300 lines.)
                if self.stats.late_logged < 300 {
                    if let Some(s) = SNAPS.lock().get(&k).filter(|s| s.late) {
                        self.stats.late_logged += 1;
                        crate::info!("native exec: a snapshot taken late applied at title flip {} (the executor's {}): label {:#x} func {} reference {:#x} mask {:#x}, at the walk {:x?}, guest now {:x?}, {:.1} ms after the walk made it", self.img.title_flip, self.flips, s.addr, s.func, s.reference, s.mask, s.walk_value, guest_value(s.addr, s.wide), s.created.elapsed().as_secs_f64() * 1e3);
                    }
                }
                if fliplog && t0.elapsed() >= Duration::from_millis(20) {
                    let what = SNAPS.lock().get(&k).map(|s| format!("label {:#x} func {} reference {:#x} mask {:#x}, at the walk {:x?}, guest now {:x?}, done {}", s.addr, s.func, s.reference, s.mask, s.walk_value, guest_value(s.addr, s.wide), s.done)).unwrap_or_else(|| "gone".into());
                    let met = met_at.map_or("not by the executor".to_string(), |d| format!("{:.1} ms", d.as_secs_f64() * 1e3));
                    crate::info!("native flip-log: executor waited {:.1} ms at a snapshot's mark (flip {}): {what}; copied by the executor {took}, its moment came after {met}; main's command processor at the start (handed over, begun, this one's index): {cp0:?}", t0.elapsed().as_secs_f64() * 1e3, self.flips);
                }
                self.stats.snap_wait += t0.elapsed();
                if SNAPS.lock().get(&k).is_some_and(|s| !s.done) {
                    self.stats.snap_timeouts += 1;
                    if self.stats.snap_timeouts <= 8 {
                        let what = SNAPS.lock().get(&k).map(|s| format!("label {:#x} func {} reference {:#x} mask {:#x}, at the walk {:x?}, guest now {:x?}", s.addr, s.func, s.reference, s.mask, s.walk_value, guest_value(s.addr, s.wide)));
                        crate::warn!("native exec: a wait's snapshot not taken after {} ms at flip {} (queue {q:#x}: {}): its work reads the mirror as it is", SNAP_WAIT.as_millis(), self.flips, what.unwrap_or_default());
                    }
                }
                // (The pages shared, not copied again, in address order: the upload merges
                // neighbours into one copy.)
                let items: Option<Vec<(u64, std::sync::Arc<[u8]>)>> = SNAPS.lock().get(&k).filter(|s| s.done).map(|s| s.copied.iter().map(|(p, b)| (p << 12, b.clone())).collect());
                // (Pages this frame's work wrote: applied but for the bytes it wrote.)
                let merged: Vec<(u64, std::sync::Arc<[u8]>, Vec<(u32, u32)>)> = SNAPS.lock().get_mut(&k).filter(|s| s.done).map(|s| std::mem::take(&mut s.merged)).unwrap_or_default();

                if !merged.is_empty() {
                    let mut parts: Vec<(u64, &[u8])> = Vec::new();
                    for (p, b, keep) in &merged {
                        let mut c = 0u32;
                        for &(k0, k1) in keep {
                            if k0 > c {
                                parts.push(((p << 12) + c as u64, &b[c as usize..k0 as usize]));
                            }
                            c = c.max(k1);
                        }
                        if (c as usize) < b.len() {
                            parts.push(((p << 12) + c as u64, &b[c as usize..]));
                        }
                    }
                    if !parts.is_empty() {
                        let _ = self.ex.upload_many(&parts);
                    }
                }
                match items {
                    Some(mut items) => {
                        self.stats.snaps_applied += 1;
                        if !items.is_empty() {
                            items.sort_unstable_by_key(|i| i.0);
                            self.stats.snap_bytes += items.iter().map(|i| i.1.len() as u64).sum::<u64>();
                            // (`native coherent` with imports: the pages imported guest memory
                            // holds copied from it by the GPU, as the uploads; the rest from here.)
                            let mut copies: Vec<(ash::vk::Buffer, u64, u64, u64)> = Vec::new();
                            if alone() && COHERENT.load(Ordering::Relaxed) {
                                if let Some(im) = self.imports.as_ref() {
                                    items.retain(|(a, b)| {
                                        let n = b.len() as u64;
                                        match im.covering(*a, n).filter(|_| !self.dma_dirty.overlaps(*a >> 12, (*a + n + PAGE - 1) >> 12)) {
                                            Some((buf, off)) => {
                                                copies.push((buf, off, *a, n));
                                                false
                                            }
                                            None => {
                                                super::imports::ask(*a);
                                                true
                                            }
                                        }
                                    });
                                }
                            }
                            if !copies.is_empty() {
                                self.copies_after_gathers(&copies);
                                let _ = self.ex.copy_imports(&copies);
                                self.stats.snap_import_pages += copies.len() as u64;
                            }
                            let refs: Vec<(u64, &[u8])> = items.iter().map(|(a, b)| (*a, &b[..])).collect();
                            if !refs.is_empty() {
                                let _ = self.ex.upload_many(&refs);
                            }
                        }
                    }
                    None => self.stats.snaps_missed += 1,
                }
            }
            Op::Upload(v) => {
                let Some(&k) = self.cur_snap.get(&q) else { return };
                let g = SNAPS.lock();
                if let Some(s) = g.get(&k).filter(|s| s.done) {
                    self.stats.snap_patched += snap_patch_items(s, v);
                }
            }
            Op::Dispatch(d) => self.snap_disp(d),
            Op::Draw(d) => {
                if d.loads_done {
                } else if let Some(si) = d.snap {
                    d.loads_done = true;
                    let g = SNAPS.lock();
                    let pre = d.vs.2.pre.clone();
                    self.stats.snap_words += snap_patch_rec(&g, si, &mut d.vs.2, &pre.srcs.loads);
                    if let Some(ps) = d.ps.as_mut() {
                        let pre = ps.2.pre.clone();
                        self.stats.snap_words += snap_patch_rec(&g, si, &mut ps.2, &pre.srcs.loads);
                    }
                } else if exec_takes() {
                    d.loads_done = true;
                    let foot = loads_foot();
                    let vs_clean = foot && (d.vs.2.srcs().loads.is_empty() || self.loads_clean(&d.vs.2.srcs().loads, d.h));
                    let ps_clean = foot && d.ps.as_ref().is_none_or(|ps| ps.2.srcs().loads.is_empty() || self.loads_clean(&ps.2.srcs().loads, d.h));
                    self.stats.loads_clean += vs_clean as u64 + (ps_clean && d.ps.is_some()) as u64;
                    if vs_clean && ps_clean {
                        return;
                    }
                    let pre = d.vs.2.pre.clone();
                    if !vs_clean && !pre.srcs.loads.is_empty() {
                        let (gpu, cpu) = self.mirror_split(&pre.srcs.images, &pre.srcs.loads);
                        if late_words_on() {
                            self.late_words(d.vs.2.words(), cpu.as_deref().unwrap_or(&pre.srcs.loads), d.h, d.vs.0.hash);
                        }
                        let cpu = self.loads_changed(cpu.as_deref().unwrap_or(&pre.srcs.loads), d.h);
                        if gpu_loads_check() > 0 && !d.gpu.is_empty() {
                            let g: Vec<(u64, u32, u64)> = d.gpu.iter().filter(|x| x.2 == d.vs.0.hash).copied().collect();
                            if !g.is_empty() {
                                self.gl_words(d.vs.2.words(), &cpu, d.vs.0.hash, &g);
                            }
                        }
                        self.stats.guest_words += patch_from_guest(&mut d.vs.2, &cpu, d.vs.0.hash);
                        d.vs_own_loads.extend(gpu);
                    }
                    if let Some(ps) = d.ps.as_mut().filter(|_| !ps_clean) {
                        let pre = ps.2.pre.clone();
                        if !pre.srcs.loads.is_empty() {
                            let (gpu, cpu) = self.mirror_split(&pre.srcs.images, &pre.srcs.loads);
                            if late_words_on() {
                                self.late_words(ps.2.words(), cpu.as_deref().unwrap_or(&pre.srcs.loads), d.h, ps.0.hash);
                            }
                            let cpu = self.loads_changed(cpu.as_deref().unwrap_or(&pre.srcs.loads), d.h);
                            if gpu_loads_check() > 0 && !d.gpu.is_empty() {
                                let g: Vec<(u64, u32, u64)> = d.gpu.iter().filter(|x| x.2 == ps.0.hash).copied().collect();
                                if !g.is_empty() {
                                    self.gl_words(ps.2.words(), &cpu, ps.0.hash, &g);
                                }
                            }
                            self.stats.guest_words += patch_from_guest(&mut ps.2, &cpu, ps.0.hash);
                            d.ps_own_loads.extend(gpu);
                        }
                    }
                }
            }
            Op::Flip(..) => {
                let ids: Vec<usize> = self.cur_snap.drain().map(|(_, k)| k).collect();
                let mut g = SNAPS.lock();
                for k in ids {
                    g.remove(&k);
                }
            }
            _ => {}
        }
    }

    /// A pipeline made (a compute program's, or a draw's vertex and pixel programs'): one that
    /// took 20 ms or more logged with the translator's share.
    fn note_pipe(&mut self, a: u64, b: u64, made: Duration, translated: Duration) {
        self.stats.last_pipe_flip = self.flips;
        if made >= Duration::from_millis(20) {
            self.stats.slow_pipes += 1;
            if self.stats.slow_pipes <= 40 {
                crate::info!("native exec: a pipeline for {a:016x}{} made in {:.1} ms at flip {} ({:.1} ms of it translating)", if b != 0 { format!(" and {b:016x}") } else { String::new() }, made.as_secs_f64() * 1e3, self.flips, translated.as_secs_f64() * 1e3);
            }
        }
    }

    /// `gpu_loads_check`: a sampled command's GPU loads (at most 64 dwords each) as guest memory
    /// holds them now, those on pages the records' path reads from the mirror too passed over
    /// (`mirror_split`'s: GPU work's not yet gathered), with their pages' state: 1 all copied by a
    /// take once, 2 one marked written and not copied since, 4 one the write watch marks now
    /// (written after its window's last look), 8 its window armed, 16 one GPU-written since the
    /// last drain (gathered since).
    fn gpu_loads_capture(&mut self, g: &[(u64, u32, u64)]) -> Vec<(u64, u64, Vec<u32>, u8)> {
        let every = gpu_loads_check();
        if every == 0 {
            return Vec::new();
        }
        self.stats.gl_cmds += 1;
        if self.stats.gl_cmds % every != 0 || self.probe_checks.len() > 600 {
            return Vec::new();
        }
        self.stats.gl_sampled += 1;
        let base = MARKS_BASE >> 12;
        let sh = look_shift();
        let mut out = Vec::new();
        for &(a, n, prog) in g {
            let a = a & !3;
            let n = n.min(64) as u64;
            if n == 0 || !in_span(a, 4 * n) || !in_window(a, 4 * n) || !readable(a, 4 * n) {
                self.stats.gl_passed_out += 1;
                continue;
            }
            let (p0, p1) = (a >> 12, ((a + 4 * n - 1) >> 12) + 1);
            // (Passed over where the records' path reads the mirror too, `mirror_split`'s sets: the
            // pages GPU work wrote since the last drain but gathered since stay compared, as that
            // path reads them from guest memory.)
            if self.dirty_gather.overlaps(p0, p1) || self.pending_union.overlaps(p0, p1) || self.dma_dirty.overlaps(p0, p1) {
                self.stats.gl_passed_gpu += 1;
                continue;
            }
            let words = unsafe { std::slice::from_raw_parts(a as *const u32, n as usize) }.to_vec();
            let bit = |v: &[u64], p: u64| {
                let i = (p - base) as usize;
                v.get(i / 64).is_some_and(|w| w & (1 << (i % 64)) != 0)
            };
            let mut state = 0u8;
            if (p0..p1).all(|p| p >= base && bit(&self.known, p)) {
                state |= 1;
            }
            if (p0..p1).any(|p| p >= base && wdirty_bit(p)) {
                state |= 2;
            }
            let mut d = Vec::new();
            if super::ww::peek(p0, p1, &mut d) && !d.is_empty() {
                state |= 4;
            }
            if self.arm_was_on && self.win_is_armed(p0 >> sh) {
                state |= 8;
            }
            if self.gpu_dirty.overlaps(p0, p1) {
                state |= 16;
            }
            out.push((prog, a, words, state));
        }
        out
    }

    /// `gpu_loads_check`: the captured loads' mirror words probed after the command.
    fn gpu_loads_probe(&mut self, c: Vec<(u64, u64, Vec<u32>, u8)>) {
        for (prog, a, words, state) in c {
            let n = 4 * words.len() as u64;
            let f = self.flips;
            self.check_later(ProbeWhat::GpuLoad(prog, a, words, f, state), &[(a, n)]);
        }
    }

    /// Every frame drawn: a prediction's probes recorded after the work before them (their bytes
    /// read at a later flip, `poll_probes`): (address, bytes) each; one outside the span counts
    /// as non-zero, as a read of it did.
    fn check_later(&mut self, what: ProbeWhat, ranges: &[(u64, u64)]) {
        let mut slots: Vec<(usize, usize)> = Vec::new();
        let mut after = 0u64;
        for &(a, n) in ranges {
            if !in_span(a, n) {
                slots.push((usize::MAX, n as usize));
                continue;
            }
            match self.ex.probe(a, n) {
                Ok((slot, v)) => {
                    slots.push((slot, n as usize));
                    after = after.max(v);
                }
                Err(_) => {
                    for &(s, _) in &slots {
                        if s != usize::MAX {
                            self.ex.probe_release(s);
                        }
                    }
                    self.stats.probes_skipped += 1;
                    return;
                }
            }
        }
        self.probe_checks.push(ProbeCheck { what, slots, after });
    }

    /// Every frame drawn, at a flip: the predictions whose probes are done checked; a wrong one
    /// counted, logged and made right for the next time.
    fn poll_probes(&mut self) {
        if self.probe_checks.is_empty() {
            return;
        }
        let checks = std::mem::take(&mut self.probe_checks);
        let mut keep = Vec::new();
        for c in checks {
            if !self.ex.done(c.after) {
                keep.push(c);
                continue;
            }
            let bytes: Vec<Option<Vec<u8>>> = c.slots.iter().map(|&(s, n)| (s != usize::MAX).then(|| self.ex.probe_bytes(s, n))).collect();
            for &(s, _) in &c.slots {
                if s != usize::MAX {
                    self.ex.probe_release(s);
                }
            }
            self.stats.probes_checked += 1;
            match c.what {
                ProbeWhat::Fill(dk, predicted) => {
                    let zero = bytes.iter().all(|b| b.as_ref().is_some_and(|b| b.iter().all(|&x| x == 0)));
                    if zero != predicted {
                        self.stats.mispredicts += 1;
                        if self.stats.mispredicts <= 8 {
                            crate::info!("native exec: an image fill predicted wrongly at flip {}: {:#x} {}x{}x{} {:?} written by {:016x} {} (predicted {})", self.flips, dk.0.base, dk.0.width, dk.0.height, dk.0.layers, dk.0.format, dk.1, if zero { "zero" } else { "not zero" }, if predicted { "zero" } else { "not zero" });
                        }
                        self.fill_decisions.insert(dk, zero);
                    }
                }
                ProbeWhat::Clear(dk, predicted) => {
                    let actual = bytes.first().and_then(|b| b.as_ref()).and_then(|b| {
                        let words: Vec<u32> = b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
                        crate::gpu::images::uniform_word(&words)
                    });
                    if actual != predicted {
                        self.stats.mispredicts += 1;
                        if self.stats.mispredicts <= 8 {
                            crate::info!("native exec: a fast clear predicted wrongly at flip {}: metadata {:#x} written by {:016x}: {actual:x?} (predicted {predicted:x?})", self.flips, dk.0, dk.1);
                        }
                        self.clear_decisions.insert(dk, actual);
                    }
                }
                ProbeWhat::GpuLoad(prog, a, want, flip, state) => {
                    let got: Vec<u32> = bytes.first().and_then(|b| b.as_ref()).map(|b| b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()).unwrap_or_default();
                    if got.len() != want.len() {
                        self.stats.gl_passed_out += 1;
                        continue;
                    }
                    self.stats.gl_loads += 1;
                    let e = self.stats.gl_by_prog.entry(prog).or_insert([0; 3]);
                    e[0] += 1;
                    let Some(k) = (0..want.len()).find(|&k| got[k] != want[k]) else {
                        self.stats.gl_same += 1;
                        continue;
                    };
                    let now: Option<Vec<u32>> = readable(a, 4 * want.len() as u64).then(|| unsafe { std::slice::from_raw_parts(a as *const u32, want.len()) }.to_vec());
                    let newer = now.as_ref().is_some_and(|v| *v == got);
                    if newer {
                        self.stats.gl_newer += 1;
                        e[1] += 1;
                    } else {
                        self.stats.gl_other += 1;
                        e[2] += 1;
                    }
                    let diff = (0..want.len()).filter(|&j| got[j] != want[j]).count();
                    if self.stats.gl_logged < 80 {
                        self.stats.gl_logged += 1;
                        crate::info!("native exec: GPU loads check: program {prog:016x} at flip {flip} (read at {}), load {a:#x}+{} dwords (allocator {}, pages: copied {}, marked {}, written after the last look {}, armed {}, GPU-written since the drain {}): {diff} dwords differ, the first {k}: guest memory {:#x} at the command, the mirror {:#x}, guest memory now {}", self.flips, want.len(), crate::engine::owner(a), state & 1 != 0, state & 2 != 0, state & 4 != 0, state & 8 != 0, state & 16 != 0, want[k], got[k], now.as_ref().map_or("unreadable".to_string(), |v| format!("{:#x}", v[k])));
                    }
                }
            }
        }
        self.probe_checks = keep;
    }

    /// Every frame drawn: the executor's time since its last report, a flip: by kind of op, the
    /// snapshots applied before ops, idle and blocked, its GPU waits and submissions within it,
    /// and what it uploaded.
    /// Every frame drawn: the mirror's bound pages the walk has not touched in the last `keep` of
    /// its flips (nor ever, unknown: kept), proposed for giving back (`MIRROR_PROPOSED`; the walk
    /// confirms those still untouched and sends `Op::MirrorRelease`). One proposal at a time, at
    /// most 64k pages (4 GiB).
    /// Whether mirror page `g` (of `per` guest pages from `SPAN_BASE`) holds GPU results guest
    /// memory does not hold yet (`mirror_trim`, `Op::MirrorRelease`: kept bound).
    fn gpu_busy(&self, g: u64, per: u64) -> bool {
        let p0 = (SPAN_BASE >> 12) + g * per;
        self.gpu_dirty.overlaps(p0, p0 + per) || self.dirty_gather.overlaps(p0, p0 + per) || self.dma_dirty.overlaps(p0, p0 + per) || self.pending_union.overlaps(p0, p0 + per)
    }

    fn mirror_trim(&mut self, keep: u64) {
        if self.ex.mirror.base != SPAN_BASE || self.ex.mirror.page != 1 << TOUCH_SHIFT {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                crate::info!("native exec: the mirror's pages are not given back: its base {:#x} and page {} bytes are not the walk's ({:#x}, {})", self.ex.mirror.base, self.ex.mirror.page, SPAN_BASE, 1u64 << TOUCH_SHIFT);
            }
            return;
        }
        let now = WALK_FLIP.load(Ordering::Relaxed) + 1;
        if now <= keep || !MIRROR_PROPOSED.lock().is_empty() {
            return;
        }
        let t = touch_map();
        let per = 1u64 << (TOUCH_SHIFT - 12);
        let cold: Vec<u64> = self
            .ex
            .mirror
            .bound_pages()
            .into_iter()
            .filter(|&g| {
                let last = t.get(g as usize).map_or(0, |e| e.load(Ordering::Relaxed)) as u64;
                last != 0 && last + keep < now && !self.gpu_busy(g, per)
            })
            .take(1 << 16)
            .collect();
        if !cold.is_empty() {
            self.stats.mirror_proposed += cold.len() as u64;
            MIRROR_PROPOSED.lock().push((now, cold));
        }
    }

    fn report_time(&mut self) {
        if self.ex.stats.mdi_draws > 0 {
            let s = &self.ex.stats;
            crate::info!("native exec: multi-draw census so far: {} draws, {} could join the one before them (same instance, pipeline, set, state); {} indirect, {} of them of the same shape too, {} with their records end to end", s.mdi_draws, s.mdi_joins, s.mdi_indirect, s.mdi_ind_joins, s.mdi_contig);
        }
        if prog_census() {
            crate::info!("native exec: the walk's commands by program (DS_NATIVE_PROG_CENSUS) {}", prog_census_line(self.flips));
        }
        let st = &self.stats;
        let x = self.ex.stats;
        let ls = |i: usize| LOOK_STATS[i].load(Ordering::Relaxed);
        let cur = TimeRep { at: Instant::now(), flips: self.flips, queues: st.t_queues, queue_ids: st.t_queue_ids, draws: st.draws, dispatches: st.dispatches, busy: st.busy, idle: st.idle, blocked: st.blocked, wait_ns: x.wait_ns, flush_ns: x.flush_ns, sub_ns: x.submit_thread_ns, sub_jw: x.submit_job_wait_ns, upload_bytes: x.upload_bytes, snap_bytes: st.snap_bytes, kinds: st.t_kinds, snap_apply: st.t_snap_apply, snap_marks: st.t_snap_marks, snap_wait: st.snap_wait, snaps_missed: st.snaps_missed, frame_wait: st.t_frame_wait, full_barriers: x.full_barriers, light_barriers: x.light_barriers, draw_parts: st.draw_parts, take_parts: st.take_parts, counts: [x.passes, x.indirect, x.guarded, st.take_looks, st.takes, ALONE_READ_WAITS[0].load(Ordering::Relaxed), ALONE_READ_WAITS[1].load(Ordering::Relaxed), x.gpu_busy_ns, x.run_dispatches, x.runs, x.run_breaks, st.waits_quiet, super::shadow::WALK_WAITS[0].load(Ordering::Relaxed), super::shadow::WALK_WAITS[1].load(Ordering::Relaxed), super::shadow::REUSED[0].load(Ordering::Relaxed), super::shadow::REUSED[1].load(Ordering::Relaxed), st.chunk_flushes, x.batch_why[0], x.batch_why[1], x.batch_why[2], x.batch_why[3], x.batch_why[4], x.ring_copied_bytes, st.look_waits, st.look_wait_ns, st.waits_floor, ls(0), ls(2), ls(1), ls(3), ls(7), ls(4), ls(6), ls(5)] };
        if let Some(p) = self.last_rep {
            let fl = cur.flips.saturating_sub(p.flips).max(1) as f64;
            let secs = (cur.at - p.at).as_secs_f64();
            let ms = |a: Duration, b: Duration| a.saturating_sub(b).as_secs_f64() * 1e3 / fl;
            let mut kinds: Vec<(f64, &str)> = (0..OP_KINDS.len()).map(|i| (ms(cur.kinds[i], p.kinds[i]), OP_KINDS[i])).filter(|k| k.0 >= 0.01).collect();
            // (The ops' time by queue, a line of its own: `nwin.py` reads the line below.)
            let byq: Vec<String> = (0..8).filter(|&i| cur.queue_ids[i] != 0 || cur.queues[i] > Duration::ZERO).map(|i| format!("{:#x} {:.2}", cur.queue_ids[i], ms(cur.queues[i], p.queues[i]))).collect();
            crate::info!("native exec: the last {} flips' ops by queue (ms a flip): {}", fl as u64, byq.join(", "));
            kinds.sort_by(|a, b| b.0.total_cmp(&a.0));
            let kinds: Vec<String> = kinds.iter().map(|(t, n)| format!("{n} {t:.2}")).collect();
            crate::info!(
                "native exec: the last {} flips in {:.1} s ({:.1} a second), a flip: {:.0} draws and {:.0} dispatches, busy {:.1} ms (ops: {}; snapshots applied before ops {:.2} (at their marks {:.2}), of it waiting for them {:.2}, {} missed, {} taken late and {} by the executor so far, {} on main's command processor's thread as it began their submissions ({:.0} ms in all: {} copies there over {} pages, {:.0} ms waiting for copies begun elsewhere), pages copied {} and {} found as at the walk so far; image refresh checks so far {:.1} ms in all, flips whose textures waited for the refresh's thread {}), idle {:.1}, blocked {:.1}; within them waiting for its GPU {:.1} ms ({:.1} at flips for the frame before last) and submitting {:.1} (the submission thread {:.1} on its own, {:.1} waiting for the recording worker's batches); barriers {:.0} full and {:.0} light; draws' parts: pipeline key {:.2}, records and images {:.2}, targets {:.2}, recording {:.2}; takes' parts: windows due {:.2}, looks {:.2}, pages {:.2}, copies {:.2}; uploads {:.1} MiB ({:.1} from snapshots); so far {} image fills and {} fast clears predicted, {} checks done, {} wrong, {} unchecked; {} pictures published, {} skipped for want of a free slot (the window's newest done {}); ops failed so far: {}; T#s read again so far {}, as at the walk {}, not read {} (in pages GPU work wrote that guest memory does not hold yet, or unreadable), changed {} (to one of no image (a null T#, or none main's cache holds) {}, no room {})",
                fl as u64,
                secs,
                fl / secs.max(1e-9),
                cur.draws.saturating_sub(p.draws) as f64 / fl.max(1.0),
                cur.dispatches.saturating_sub(p.dispatches) as f64 / fl.max(1.0),
                ms(cur.busy, p.busy),
                kinds.join(", "),
                ms(cur.snap_apply, p.snap_apply),
                ms(cur.snap_marks, p.snap_marks),
                ms(cur.snap_wait, p.snap_wait),
                cur.snaps_missed.saturating_sub(p.snaps_missed),
                SNAP_LATE.load(Ordering::Relaxed),
                self.stats.snaps_by_executor,
                CP_TAKEN.load(Ordering::Relaxed),
                CP_TAKEN_NS.load(Ordering::Relaxed) as f64 / 1e6,
                CP_COPIES.load(Ordering::Relaxed),
                CP_COPY_PAGES.load(Ordering::Relaxed),
                CP_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6,
                SNAP_PAGES_COPIED.load(Ordering::Relaxed),
                SNAP_PAGES_SAME.load(Ordering::Relaxed),
                self.img.stats.refresh_us as f64 / 1e3,
                self.img.stats.retex_skipped,
                ms(cur.idle, p.idle),
                ms(cur.blocked, p.blocked),
                cur.wait_ns.saturating_sub(p.wait_ns) as f64 / 1e6 / fl,
                ms(cur.frame_wait, p.frame_wait),
                cur.flush_ns.saturating_sub(p.flush_ns) as f64 / 1e6 / fl,
                cur.sub_ns.saturating_sub(p.sub_ns) as f64 / 1e6 / fl,
                cur.sub_jw.saturating_sub(p.sub_jw) as f64 / 1e6 / fl,
                cur.full_barriers.saturating_sub(p.full_barriers) as f64 / fl,
                cur.light_barriers.saturating_sub(p.light_barriers) as f64 / fl,
                ms(cur.draw_parts[0], p.draw_parts[0]),
                ms(cur.draw_parts[1], p.draw_parts[1]),
                ms(cur.draw_parts[2], p.draw_parts[2]),
                ms(cur.draw_parts[3], p.draw_parts[3]),
                ms(cur.take_parts[0], p.take_parts[0]),
                ms(cur.take_parts[1], p.take_parts[1]),
                ms(cur.take_parts[2], p.take_parts[2]),
                ms(cur.take_parts[3], p.take_parts[3]),
                cur.upload_bytes.saturating_sub(p.upload_bytes) as f64 / 1048576.0 / fl,
                cur.snap_bytes.saturating_sub(p.snap_bytes) as f64 / 1048576.0 / fl,
                self.stats.fill_predicted,
                self.stats.clear_predicted,
                self.stats.probes_checked,
                self.stats.mispredicts,
                self.stats.probes_skipped,
                self.share_n,
                self.share_skipped,
                super::present::consumed(),
                {
                    let mut v: Vec<(&String, &u64)> = self.stats.errors_by.iter().collect();
                    v.sort_by(|a, b| b.1.cmp(a.1));
                    let s: Vec<String> = v.iter().take(4).map(|(k, n)| format!("{n} \"{k}\"")).collect();
                    if s.is_empty() { "none".to_string() } else { s.join(", ") }
                },
                self.stats.tsharp_checked,
                self.stats.tsharp_same,
                self.stats.tsharp_walk,
                self.stats.tsharp_redone,
                self.stats.tsharp_bad,
                self.stats.tsharp_full
            );
            if super::shadow::item_runs() > 0 {
                item_runs_report(fl);
            }
            let per = |i: usize| cur.counts[i].saturating_sub(p.counts[i]) as f64 / fl;
            crate::info!("native exec: a flip's work in the last {} flips: {:.0} rendering instances begun, {:.0} indirect commands ({:.0} through the guard pass), {:.0} looks of the write watch for {:.0} takes ({:.0} passed waits left the looks as they were); the title's reads of GPU results waited {:.1} times for {:.1} ms, and for the walk {:.1} times for {:.1} ms; the GPU busy {:.1} ms in its command buffers; {:.0} dispatches joined into {:.0} runs ({:.1} begun anew for words an earlier dispatch of the run writes); the walk's records {:.0} reused, {:.0} written; command buffers handed to the GPU early {:.1}; batches of draws begun with none open {:.0}, in a new command buffer {:.0}, for a barrier {:.0}, for other targets {:.0}, after draws writing memory {:.0}; the records' ring copied to video memory {:.2} MiB", fl as u64, per(0), per(1), per(2), per(3), per(4), per(11), per(5), per(6) / 1e3, per(12), per(13) / 1e3, per(7) / 1e6, per(8), per(9), per(10), per(14), per(15), per(16), per(17), per(18), per(19), per(20), per(21), per(22) / 1048576.0);
            crate::info!("native exec: the takes' looks, a flip in the last {} flips: {:.1} passed waits raised the takes' floor; the executor waited {:.1} times for looks under way on the look thread ({:.2} ms); the look thread{}: {:.0} takes handed over, {:.0} looks over {:.0} windows ({:.0} pages found written, {:.1} looks that could not tell), {:.0} windows passed over as looked at after the take's stamp or under way, {:.0} armed ones left to the executor, busy {:.2} ms", fl as u64, per(25), per(23), per(24) / 1e6, if look_thread_on() { "" } else { " (off)" }, per(26), per(27), per(28), per(30), per(33), per(31), per(32), per(29) / 1e6);
            {
                let w = self.ex.stats.barrier_why;
                let all = self.ex.stats.full_barriers.max(1) as f64;
                crate::info!("native exec: full barriers so far {} by what first asked for them: CP writes {:.0}%, fills {:.0}%, copies {:.0}%, waits {:.0}%, the title's barriers {:.0}%, gathers {:.0}%, other {:.0}%; stretches of indirect dispatches so far {} of {} dispatches ({} begun anew for what an earlier one writes); the title's ordering events so far (EVENT_WRITE by type, 0x40 ACQUIRE_MEM): {}", self.ex.stats.full_barriers, 100.0 * w[0] as f64 / all, 100.0 * w[1] as f64 / all, 100.0 * w[2] as f64 / all, 100.0 * w[3] as f64 / all, 100.0 * w[4] as f64 / all, 100.0 * w[5] as f64 / all, 100.0 * (all - w.iter().sum::<u64>() as f64).max(0.0) / all, self.ex.stats.stretches, self.ex.stats.stretch_dispatches, self.ex.stats.stretch_breaks, EVENTS.iter().enumerate().filter(|(_, c)| c.load(Ordering::Relaxed) > 0).map(|(k, c)| format!("{k:#x} {}", c.load(Ordering::Relaxed))).collect::<Vec<_>>().join(", "));
                if self.ex.stats.lane_changes > 0 {
                    crate::info!("native exec: lanes: {} changes of lane so far, {} waits across them ({} of them copies after the other lane's gathers), {} joins", self.ex.stats.lane_changes, self.ex.stats.lane_waits, self.stats.lane_gath_waits, self.ex.stats.joins);
                }
                if self.ex.stats.markers > 0 {
                    crate::info!("native exec: labels' dwords written as buffer markers so far {} (DS_NATIVE_LABEL_MARKERS)", self.ex.stats.markers);
                }
                let sites = ::native::exec::barrier_sites();
                if !sites.is_empty() {
                    let n: u64 = sites.iter().map(|e| e.2).sum();
                    crate::info!("native exec: full barriers' first askers so far ({n}): {}", sites.iter().take(24).map(|(f, l, c)| format!("{}:{l} {:.1}%", f.rsplit(['/', '\\']).next().unwrap_or(f), 100.0 * *c as f64 / n.max(1) as f64)).collect::<Vec<_>>().join(", "));
                }
            }
            if take_owners() && !self.stats.take_by_owner.is_empty() {
                let names = crate::engine::names();
                let mut by: HashMap<u8, [[u64; 7]; 4]> = HashMap::new();
                for ((o, b), c) in self.stats.take_by_owner.drain() {
                    let e = by.entry(o).or_insert([[0; 7]; 4]);
                    for k in 0..7 {
                        e[b as usize][k] += c[k];
                    }
                }
                let mut v: Vec<(u8, [[u64; 7]; 4])> = by.into_iter().collect();
                v.sort_by_key(|(_, e)| std::cmp::Reverse(e.iter().map(|x| x[3]).sum::<u64>()));
                let parts: Vec<String> = v.iter().take(10).map(|(o, e)| format!("{}: {}", names.get(o).cloned().unwrap_or_else(|| format!("owner {o}")), (0..4).map(|b| format!("{:.0}/{:.0}/{:.0}/{:.0}/{:.0}/{:.0}/{:.0}", e[b][0] as f64 / fl, e[b][1] as f64 / fl, e[b][2] as f64 / fl, e[b][3] as f64 / fl, e[b][4] as f64 / fl, e[b][5] as f64 / fl, e[b][6] as f64 / fl)).collect::<Vec<_>>().join(" | "))).collect();
                crate::info!("native exec: the takes by allocator, a flip over the last {} flips, by the submission's place in its frame (first | 2nd-4th | 5th-11th | later: looks, of them finding writes, pages copied, pages the takes' ranges read, pages a take with no look would copy, looks of a window looked at before in the same flip, of those finding writes): {}", fl as u64, parts.join("; "));
                if self.stats.blind_clock.len() > 4_000_000 {
                    self.stats.blind_clock.clear();
                }
            }
            if shares_textures() {
                crate::info!("native exec: its own images (not over main's memory): {}", self.img.private_report());
            }
            crate::info!("native exec: images made zeroed {} so far; made with fewer levels than their T#s name (their extent's chain) {}, uploads and stores past that chain left out {}", self.ex.stats.images_zeroed, self.ex.stats.levels_clamped, self.ex.stats.past_chain);
            if self.img.stats.past_limits > 0 || self.img.stats.malformed > 0 || super::shadow::GUARDED.load(Ordering::Relaxed) > 0 {
                crate::info!("native exec: views made dummies for images past the device's limits so far {}, for T#s whose first layer lies past their last {}; images the records left out, their programs' flags off, {}", self.img.stats.past_limits, self.img.stats.malformed, super::shadow::GUARDED.load(Ordering::Relaxed));
            }
            if shares_textures() {
                let st = &self.img.stats;
                crate::info!("native exec: images over main's memory so far: {} made ({} of them promoted), {} given up ({} for the executor's writes, {} main dropped or moved), {} images superseded", st.shared, st.promoted, st.share_retired, st.unshared, st.share_dropped, st.superseded);
            }
            if own_ww() {
                crate::info!("native exec: own pages the CPU wrote, taken by the submissions' snapshots so far: {} ({} as at their last copy, not taken again; {} looks put off); of those the submission's work writes again: {} taken, {} as at their last copy, {} looks that could not tell (all taken), {} handed to earlier snapshots; frame allocators' own pages taken for being unlike their last copy {}; pages this frame's work wrote applied but for its bytes {}", SNAP_OWN_PAGES.load(Ordering::Relaxed), SNAP_OWN_SAME.load(Ordering::Relaxed), SNAP_OWN_MISSED.load(Ordering::Relaxed), SNAP_FORCE_PAGES.load(Ordering::Relaxed), SNAP_FORCE_SAME.load(Ordering::Relaxed), FORCE_LOOKS_FAILED.load(Ordering::Relaxed), FORCE_EARLIER.load(Ordering::Relaxed), SNAP_FRAME_PAGES.load(Ordering::Relaxed), SNAP_MERGE_PAGES.load(Ordering::Relaxed));
            }
            if mirror_trim_on() {
                crate::info!("native exec: the mirror: {} MiB of pages bound in {} MiB of blocks; pages untouched for long proposed for giving back so far {}, unbound {} (kept for GPU results not landed {}, for the executor's own {}); the written-bit map's pages bound {} (zeroed so far {} MiB)", (self.ex.mirror.pages * self.ex.mirror.page) >> 20, self.ex.mirror.held_bytes() >> 20, self.stats.mirror_proposed, self.stats.mirror_unbound, self.stats.mirror_kept_gpu, MIRROR_KEPT_OWN.load(Ordering::Relaxed), self.ex.mirror.marks.as_ref().map_or("dense".to_string(), |m| format!("{} MiB", m.bytes >> 20)), self.ex.stats.marks_zeroed >> 20);
            }
        }
        self.last_rep = Some(cur);
    }

    /// Runs a queue's first op, which `passes` let through.
    fn run_front(&mut self, q: u32) {
        self.blocked.remove(&q);
        if let Some(&Op::Wait { addr, wide, func, reference, mask, walk, epoch, .. }) = self.queues.get(&q).and_then(|v| v.front()) {
            if wb_turn_on() && super::shadow::reset_seen(addr) {
                self.flag_pass_note(q, addr, wide, walk, epoch);
            }
            // (How it passed, for the guard's line: the label, its reference, the
            // executor's value, set in this frame, the walk's value, another queue's
            // label, guest memory now.)
            let how = format!("{addr:#x} func {func} ref {reference:#x}: own {:x?}{}, walk {:x?}, {}, guest now {:x?}", self.wait_value(addr, wide), if self.is_fresh(addr, wide) { " (this frame's)" } else { "" }, walk, if self.cross(q, addr, wide) { "another queue's" } else { "no other queue's" }, guest_value(addr, wide));
            self.last_wait.insert(q, how);
            if !self.wait_value(addr, wide).is_some_and(|v| compare(func, v & mask, reference & mask)) {
                self.stats.guest_passes += 1;
                if !self.cross(q, addr, wide) {
                    self.cpu_labels.insert(addr);
                }
            }
        }
        let Some(o) = self.queues.get_mut(&q).and_then(|v| v.pop_front()) else { return };
        let seq = self.seqs.get_mut(&q).and_then(|v| v.pop_front());
        if let (Op::Write { addr, data, .. }, Some(s)) = (&o, seq) {
            for k in 0..data.len() as u64 {
                if let Some(set) = self.pending_writes.get_mut(&(addr + 4 * k)) {
                    set.remove(&(s, q));
                    if set.is_empty() {
                        self.pending_writes.remove(&(addr + 4 * k));
                    }
                }
            }
        }
        let t = Tick::now();
        self.run_op(q, o);
        // (`chunk_us`: the command buffer handed to the GPU once recorded that long, so the GPU
        // works on a large submission's first part while the rest is recorded.)
        let cu = chunk_us();
        if cu > 0 {
            if !self.ex.recording() {
                self.chunk_t = None;
            } else if let Some(c) = self.chunk_t {
                if c.elapsed() >= Duration::from_micros(cu) {
                    let _ = self.ex.flush();
                    self.chunk_t = None;
                    self.stats.chunk_flushes += 1;
                }
            } else {
                self.chunk_t = Some(t);
            }
        }
        let took = t.elapsed();
        self.stats.busy += took;
        if took >= Duration::from_micros(200) || PUBLISH_N.fetch_add(1, Ordering::Relaxed) & 63 == 0 {
            self.publish();
        }
    }

    /// The hitch census: the executor's running totals published (`LIVE`, `explain_frame`).
    fn publish(&self) {
        let st = &self.stats;
        let mut cyc = 0u64;
        // SAFETY: the current thread's pseudo-handle and a u64 for the count.
        unsafe { windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(windows_sys::Win32::System::Threading::GetCurrentThread(), &mut cyc) };
        // SAFETY: reads the time-stamp counter.
        let tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let x = ExecSample { cyc, tsc, at: Instant::now(), flips: self.flips, busy: st.busy, idle: st.idle, blocked: st.blocked, kinds: st.t_kinds, gpu_ns: self.ex.stats.gpu_busy_ns, wait_ns: self.ex.stats.wait_ns, cs: [st.cs_inline_n, st.cs_waits], cs_t: [st.cs_inline, st.prebuild_wait], gfx: [st.gfx_pipes.saturating_sub(st.gfx_prebuilt), st.gfx_waits], gfx_t: [st.gfx_inline, st.gfx_prebuild_wait], draws: st.draws, dispatches: st.dispatches, reads: [ALONE_READ_WAITS[0].load(Ordering::Relaxed), ALONE_READ_WAITS[1].load(Ordering::Relaxed)], dparts: st.draw_parts, xparts: [st.t_place, st.t_views, st.t_record] };
        *LIVE.lock() = Some(x);
    }

    /// A wait blocked over `FORCE_AFTER` while nothing runs passes when guest
    /// memory satisfies it.
    fn force(&mut self) -> bool {
        let mut any = false;
        let ids: Vec<u32> = self.blocked.iter().filter(|(_, t)| t.elapsed() > FORCE_AFTER).map(|(q, _)| *q).collect();
        for q in ids {
            let Some(Op::Wait { addr, wide, func, reference, mask, .. }) = self.queues.get(&q).and_then(|v| v.front()) else { continue };
            let (addr, wide, func, reference, mask) = (*addr, *wide, *func, *reference, *mask);
            let g = guest_value(addr, wide);
            if g.is_some_and(|v| compare(func, v & mask, reference & mask)) {
                self.queues.get_mut(&q).unwrap().pop_front();
                if let Some(v) = self.seqs.get_mut(&q) {
                    v.pop_front();
                }
                self.blocked.remove(&q);
                self.guest_too.insert(addr);
                self.stats.forced += 1;
                if self.stats.forced <= 8 {
                    crate::warn!("native exec: queue {q:#x}: a wait on {addr:#x} (function {func}, reference {reference:#x}, mask {mask:#x}) blocked over 2 s, own value {:?}: passes on guest memory's {:#x}", self.wait_value(addr, wide), g.unwrap_or(0));
                }
                any = true;
            }
        }
        any
    }

    /// Alone mode: a command processor effect (`GuestOp`). A flip's slot is reserved now (the open
    /// work submitted first while the flip queue is full: it paces the title, as main's command
    /// processor does); the writes, timestamps, interrupts and the flip's commit are made by the
    /// guest thread once the GPU has passed the work submitted so far.
    fn guest(&mut self, g: GuestOp) -> Result<(), String> {
        let lw = label_watch();
        if lw != 0 && g.addr <= lw && lw < g.addr + 4 * g.data.len().max(1) as u64 && label_line() {
            crate::info!("native exec: label {lw:#x} at flip {}: an effect of queue {:#x} writes {:x?} (timestamp {}, copy {:?})", self.flips, self.cur_queue, g.data, g.timestamp, g.copy);
        }
        self.guest_with(g, None)
    }

    /// `guest`, with `extra` made after the effect's write-backs (a submission's end).
    fn guest_with(&mut self, g: GuestOp, extra: Option<GuestDone>) -> Result<(), String> {
        self.guest_point(g, extra, false)
    }

    /// The effect function. With exact write-backs a gather point is a flip, a submission's end
    /// (`extra`) or `force` (the executor blocked: a label the CPU waits for is never held behind
    /// work that waits for the CPU); the effects between are held and made with the next point's
    /// gather, in order. (A gather at every effect, three full barriers each, hundreds a frame,
    /// held the boot to ~1 flip in 1.4 s, run -150849.)
    fn guest_point(&mut self, g: GuestOp, extra: Option<GuestDone>, force: bool) -> Result<(), String> {
        let point = g.flip.is_some() || extra.is_some() || force;
        let point_kind: u64 = if g.flip.is_some() { 1 } else if extra.is_some() { 2 } else if force { 3 } else { 0 };
        let mut acts = Vec::new();
        if let Some((handle, index, arg, tag, hand)) = g.flip {
            use crate::hle::libs::videoout;
            let mut r = videoout::reserve_flip(handle, index, arg, tag);
            if r == Err(videoout::ERR_FLIP_QUEUE_FULL) {
                self.ex.flush()?;
                let tq = Instant::now();
                while r == Err(videoout::ERR_FLIP_QUEUE_FULL) && !crate::gpu::shutting_down() {
                    std::thread::sleep(Duration::from_micros(500));
                    r = videoout::reserve_flip(handle, index, arg, tag);
                }
                let d = tq.elapsed();
                if d > Duration::from_millis(100) {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 40 {
                        crate::info!("native exec: alone mode: the flip of buffer {index} waited {:.0} ms for room in the flip queue at the executor's flip {}; {} of the title's reads of GPU results waiting", d.as_secs_f64() * 1e3, self.flips, READS_WAITING.load(Ordering::Relaxed));
                    }
                }
            }
            static FLIP_LOG: AtomicU64 = AtomicU64::new(0);
            if FLIP_LOG.fetch_add(1, Ordering::Relaxed) < 60 {
                crate::info!("native exec: alone mode: flip of buffer {index} reserved at the executor's flip {} ({:?})", self.flips, r);
            }
            match r {
                Ok(t) => acts.push(GuestDone::Commit(t, [hand[0], hand[1], hand[2], hand[3], super::shadow::hand_clock_ns()])),
                Err(e) => crate::warn!("native exec: alone mode: flip of buffer {index} (handle {handle:#x}) failed ({e:#x})"),
            }
            crate::gpu::FRAMES.fetch_add(1, Ordering::Relaxed);
        }
        if !g.data.is_empty() {
            acts.push(GuestDone::Write(g.addr, g.data));
        }
        if g.timestamp {
            acts.push(GuestDone::Clock(g.addr));
        }
        if let Some(c) = g.interrupt {
            acts.push(GuestDone::Eop(c));
        }
        if let Some((src, n)) = g.copy {
            acts.push(GuestDone::Copy(src, g.addr, n));
        }
        if let Some((buf, size, flags)) = g.lod {
            if buf != 0 && size >= crate::gpu::lodstats::BUFFER_BYTES {
                let reset = (flags >> 19) & 1 != 0;
                // (Measured by the native modules, `compile::lod_stats_on`: the statistics copied
                // after the work so far, read once the GPU passed it.)
                let measured = if ::native::compile::lod_stats_on() {
                    let slot = crate::gpu::lodstats::take_slot();
                    match self.ex.lod_stats_copy(slot as u64, reset) {
                        Ok(()) => Some((slot, self.ex.lod_stats_slot(slot as u64))),
                        Err(e) => {
                            crate::gpu::lodstats::release_slot(slot);
                            crate::warn!("native exec: alone mode: the LOD statistics not copied: {e}");
                            None
                        }
                    }
                } else {
                    None
                };
                acts.push(GuestDone::Lod(buf, reset, measured));
            }
        }
        // (The small ranges the dispatches since the last effect wrote, copied after their work and
        // written to guest memory before the effect: the CPU's counters and flags.)
        let mut wbs: Vec<(u64, u64, u64)> = Vec::new();
        let mut wb_pages = Pages::default();
        if !self.wb_pending.is_empty() {
            let mut r = std::mem::take(&mut self.wb_pending);
            r.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for (a, n) in r {
                match merged.last_mut() {
                    Some(l) if a <= l.0 + l.1 => l.1 = l.1.max(a + n - l.0),
                    _ => merged.push((a, n)),
                }
            }
            if landed_exact() {
                let (lo, hi) = (MARKS_BASE, MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES);
                for &(a, n) in &merged {
                    let (a0, a1) = (a.max(lo), (a + n).min(hi));
                    if a1 > a0 {
                        wb_pages.add(a0 >> 12, (a1 + PAGE - 1) >> 12);
                    }
                }
            }
            wbs = self.ex.wb_copy_many(&merged)?;
        }
        if let Some(e) = extra {
            acts.push(e);
        }
        if exact_wb() && !point && wbs.is_empty() {
            self.held.append(&mut acts);
            self.stats.held_acts += 1;
            return Ok(());
        }
        if exact_wb() && !self.held.is_empty() {
            let mut h = std::mem::take(&mut self.held);
            h.append(&mut acts);
            acts = h;
        }
        // (`landed_exact`: the guest thread's own writes, labels, timestamps, COPY_DATA and LOD
        // statistics, stamped as they land with the range write-backs: the gathers' pages do not
        // hold them, and the stamps by block had covered them only where GPU work wrote their
        // block. 2-4 load words a boot had changed with no stamp at the level start, runs -020441
        // and -023506.)
        if landed_exact() {
            let (lo, hi) = (MARKS_BASE, MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES);
            for a in &acts {
                let (d, n) = match a {
                    GuestDone::Write(d, v) => (*d, 4 * v.len() as u64),
                    GuestDone::Clock(d) => (*d, 8),
                    GuestDone::Copy(_, d, n) => (*d, *n),
                    GuestDone::Lod(d, _, _) => (*d, crate::gpu::lodstats::BUFFER_BYTES),
                    _ => continue,
                };
                let (a0, a1) = (d.max(lo), (d + n).min(hi));
                if a1 > a0 {
                    wb_pages.add(a0 >> 12, (a1 + PAGE - 1) >> 12);
                }
            }
        }
        // (Imports asked for or dropped since: made or dropped before the gather reads the table.)
        if let Some(im) = self.imports.as_mut() {
            if super::imports::pending() || im.has_graves() || im.has_entries() {
                let _ = self.ex.flush();
                let (dev, sem, v) = self.ex.timeline_info();
                let passed = unsafe { dev.get_semaphore_counter_value(sem) }.unwrap_or(0);
                im.service(&self.ex.gpu, v, passed, self.flips);
            }
        }
        // (Exact write-backs: the dwords the work since the last gather stored, gathered after it
        // and written to guest memory first, NATIVE-DESIGN.md 7k.)
        let gathered = exact_wb() && std::mem::take(&mut self.gather_due);
        let mut written: Vec<(u64, u64)> = Vec::new();
        let mut gathered_pages: Option<Pages> = None;
        let mut gath_by_lane: Option<[Pages; 2]> = None;
        if gathered {
            let d = std::mem::take(&mut self.dirty_gather);
            if self.ex.lanes_active() {
                gath_by_lane = Some(std::mem::take(&mut self.dirty_by_lane));
            }
            // (`DS_NATIVE_ALONE_TELL_MAIN=1`, diagnosis: told to main's write tracking. On by default it
            // made the gameplay picture far worse, a green face, blue stone, the screen white then
            // blue, run -202618: main's cache reloaded images whose truth is the executor's.)
            static TELL: OnceLock<bool> = OnceLock::new();
            if *TELL.get_or_init(|| std::env::var("DS_NATIVE_ALONE_TELL_MAIN").ok().as_deref() == Some("1")) {
                written = d.0.iter().map(|(&a, &b)| (a << 12, (b - a) << 12)).collect();
            }
            self.stats.gath_sum += d.len();
            for (&a, &b) in &d.0 {
                self.gath_flip.add(a, b);
            }
            if gather_owners() {
                for (&a, &b) in &d.0 {
                    let mut p = a;
                    while p < b {
                        let e = b.min(((p >> 8) + 1) << 8);
                        *self.stats.gath_owners.entry(crate::engine::owner(p << 12)).or_default() += e - p;
                        p = e;
                    }
                }
            }
            gathered_pages = Some(d);
        }
        // (Each lane's map gathered on its lane, NATIVE-DESIGN.md 7m step c.)
        if gathered {
            // (The gathers' census in order, `DS_NATIVE_WB_OWNERS=1`: the flip, the point, the queue.)
            if self.stats.wbc_idx.0 != self.flips {
                self.stats.wbc_idx = (self.flips, 0);
            }
            self.ex.wbc_tag = (self.flips << 32) | (point_kind << 24) | ((self.cur_queue as u64 & 0xffff) << 8) | (self.stats.wbc_idx.1 & 0xff);
            self.stats.wbc_idx.1 += 1;
        }
        if point_kind == 1 {
            PROBE_ARMED.store(true, Ordering::Relaxed);
        } else if gathered && probe_spin() > 0 && PROBE_ARMED.swap(false, Ordering::Relaxed) {
            self.ex.spin(probe_spin())?;
        }
        let gathers = if gathered { self.ex.gather_lanes(MARKS_BASE)? } else { Vec::new() };
        if acts.is_empty() && wbs.is_empty() && !gathered {
            return Ok(());
        }
        self.ex.flush()?;
        let (dev, sem, v) = self.ex.timeline_info();
        if let Some(by) = gath_by_lane.filter(|b| !b[0].is_empty() || !b[1].is_empty()) {
            self.gath_lanes.push_back((v, by, [self.ex.lane_submitted(0), self.ex.lane_submitted(1)]));
        }
        if let Some(p) = gathered_pages.filter(|p| !p.is_empty()) {
            for (&a, &b) in &p.0 {
                self.pending_union.add(a, b);
            }
            self.gather_pending.push_back((v, p));
        }
        if !wb_pages.is_empty() {
            self.ranges_pending.push_back((v, wb_pages));
        }
        if !gathers.is_empty() {
            let n = gathers.len();
            for (i, (ring, heads, k)) in gathers.into_iter().enumerate() {
                acts.insert(i, GuestDone::Gather(ring, heads, k));
            }
            if !written.is_empty() {
                acts.insert(n, GuestDone::Written(written));
            }
        }
        if !wbs.is_empty() {
            self.ex.wb_assign(v);
            static WB_REP: parking_lot::Mutex<Option<(Instant, u64, u64, u64, u64, u64)>> = parking_lot::Mutex::new(None);
            let st = self.ex.stats;
            let mut rep = WB_REP.lock();
            let (t, c0, b0, w0, n0, s0) = *rep.get_or_insert((Instant::now(), st.wb_copies, st.wb_bytes, st.wb_waits, st.wb_wait_ns, st.wb_stuck));
            if t.elapsed() >= Duration::from_secs(10) {

                crate::info!("native exec: alone mode: write-backs in the last {:.1} s: {} ranges, {:.1} MiB; {} waits for older ones ({:.1} ms), {} left out at a wait's limit; snapshot pages left as the walk read them by the write watch's word so far {}; the title's reads of GPU results that waited so far {} ({} ms, {} at the limit)", t.elapsed().as_secs_f64(), st.wb_copies - c0, (st.wb_bytes - b0) as f64 / 1048576.0, st.wb_waits - w0, (st.wb_wait_ns - n0) as f64 / 1e6, st.wb_stuck - s0, SNAP_PAGES_WW.load(Ordering::Relaxed), ALONE_READ_WAITS[0].load(Ordering::Relaxed), ALONE_READ_WAITS[1].load(Ordering::Relaxed) / 1000, ALONE_READ_WAITS[2].load(Ordering::Relaxed));
                *rep = Some((Instant::now(), st.wb_copies, st.wb_bytes, st.wb_waits, st.wb_wait_ns, st.wb_stuck));
            }
            drop(rep);
            let (base, rel) = self.ex.wb_info();
            static WB_LOGGED: AtomicU64 = AtomicU64::new(0);
            if WB_LOGGED.fetch_add(1, Ordering::Relaxed) < 10 {
                crate::info!("native exec: alone mode: {} ranges ({} bytes) written back after timeline value {v}", wbs.len(), wbs.iter().map(|e| e.2).sum::<u64>());
            }
            acts.insert(0, GuestDone::WriteBacks(base, wbs, rel, v));
        }
        if GUEST_SENT.fetch_add(1, Ordering::Relaxed) < 30 {
            crate::info!("native exec: alone mode: {} guest effects after timeline value {v} (flip {})", acts.len(), self.flips);
        }
        if exact_wb() {
            static EXACT_REP: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
            let mut t = EXACT_REP.lock();
            if t.is_none_or(|t| t.elapsed() >= Duration::from_secs(10)) {
                *t = Some(Instant::now());
                crate::info!("native exec: alone mode: exact write-backs so far: {} gathers, {} pages ({} dwords) written to guest memory, {} pages dropped (the ring full; its peak {} of {} records), {} skipped (not wanted); {} effects held to a gather point, {} points forced by a blocked executor; the title's reads of GPU results that waited {} ({} ms, {} at the limit)", self.ex.stats.wb_gathers, WB_APPLIED[0].load(Ordering::Relaxed), WB_APPLIED[1].load(Ordering::Relaxed), WB_APPLIED[2].load(Ordering::Relaxed), WB_PEAK.load(Ordering::Relaxed), ::native::exec::WB_RING_N.load(Ordering::Relaxed), WB_APPLIED[3].load(Ordering::Relaxed), self.stats.held_acts, self.stats.forced_points, ALONE_READ_WAITS[0].load(Ordering::Relaxed), ALONE_READ_WAITS[1].load(Ordering::Relaxed) / 1000, ALONE_READ_WAITS[2].load(Ordering::Relaxed));
                if let Some(im) = self.imports.as_ref() {
                    let direct = self.ex.wbg.as_ref().map_or(0, |g| unsafe { std::ptr::read_volatile((g.ring.ptr as *const u32).add(5)) });
                    crate::info!("native exec: alone mode: imports: {} live, {} made ({} MiB), {} dropped, {} failed, {} put off beside fresh unmaps, {} made over a mapping change before their install and freed unused, at most {} asks in a round of the import worker, {} with their table entries written once the work before them was done; {} pages stored straight into guest memory by the gather; {} copies from them into the mirror ({} MiB; {} of them a snapshot's pages), {} gathers before such a copy; takes at execution {} ({} looks of the write watch, {} pages copied by the GPU, {} from here, {} filled with zeros of {} marked zero at commits (left out: {:?} by not told, marked written, GPU results pending, no mark; marks cleared {:?} by OS takes, looks, host writes, mapping changes, untold looks, landed ranges, landed stamps, guest writes; without a mark by what last changed it {:?}; audited {:?}: read, holding data written since the look, holding data the marks missed), {} windows the write watch could not tell), {} records' load words read from guest memory, {} copied from the mirror; take checks {} ({} pages compared, {} differed: {} marked at the take, {} marked after it, {} marked by neither)", im.live(), im.made(), im.made_bytes() >> 20, im.dropped, im.fails(), im.settles(), im.early, im.round_max(), im.entries_late, direct, self.ex.stats.import_copies, self.ex.stats.import_bytes >> 20, self.stats.snap_import_pages, self.stats.import_gathers, self.stats.takes, self.stats.take_looks, self.stats.take_gpu_pages, self.stats.take_cpu_pages, self.stats.take_zero_pages, super::ww::zero_stats()[0], self.stats.zero_rej, &super::ww::zero_clears()[..8], &self.stats.zero_nomark[..10], self.stats.zero_audit, self.stats.take_untold, self.stats.guest_words, self.stats.mirror_words, self.stats.take_checks, self.stats.check_pages, self.stats.check_differ, self.stats.check_at_take, self.stats.check_after, self.stats.check_unmarked);
                }
            }
        }
        LAST_SENT_V.fetch_max(v, Ordering::Release);
        guest_send(dev, sem, v, acts);
        Ok(())
    }

    /// Lanes: copies from imported guest memory into the mirror (`copies`: buffer, offset, address,
    /// bytes), recorded on this lane, after the other lane's gathers of their pages still in flight
    /// (`gath_lanes`; this lane's own are before them in its queue's order).
    fn copies_after_gathers(&mut self, copies: &[(ash::vk::Buffer, u64, u64, u64)]) {
        if self.gath_lanes.is_empty() {
            return;
        }
        let done = GUEST_V_DONE.load(Ordering::Acquire);
        while self.gath_lanes.front().is_some_and(|e| e.0 <= done) {
            self.gath_lanes.pop_front();
        }
        let other = 1 - self.ex.cur_lane();
        let mut need = 0u64;
        for (_, by, lv) in &self.gath_lanes {
            if lv[other] > need && copies.iter().any(|&(_, _, a, n)| by[other].overlaps(a >> 12, (a + n + PAGE - 1) >> 12)) {
                need = lv[other];
            }
        }
        if need > 0 {
            self.stats.lane_gath_waits += 1;
            if let Err(e) = self.ex.lane_wait(other, need) {
                crate::warn!("native exec: lanes: a copy's wait for the other lane's gather: {e}");
            }
        }
    }

    /// `exec_takes`: the pages of `ranges` (page numbers) the CPU wrote since the last take of them
    /// (the write watch's marks, taken now) and those never copied, copied into the mirror before
    /// the command: those imported guest memory covers by the GPU, in its order (a gather first
    /// where GPU work wrote them since the last one), the rest from here (a drain first where GPU
    /// work wrote them since the last drain).
    /// The counts an upload or a take moves (`run_op`'s log of a long one): the take's pages by
    /// the GPU and from here, its four parts' ns, its looks, the drains and their ns, the bytes
    /// through the ring, the imports' copies and the uploads, the ring waits and the GPU waits' ns.
    fn up_counts(&self) -> [u64; 15] {
        let (st, x) = (&self.stats, &self.ex.stats);
        let ns = |d: Duration| d.as_nanos() as u64;
        [st.take_gpu_pages, st.take_cpu_pages, ns(st.take_parts[0]), ns(st.take_parts[1]), ns(st.take_parts[2]), ns(st.take_parts[3]), st.take_looks, st.sync_drains, ns(st.t_sync), x.ring_copied_bytes, x.import_bytes, x.upload_bytes, x.ring_waits, x.wait_ns, st.take_zero_pages]
    }

    fn take_op(&mut self, mut ranges: Vec<(u64, u64)>, at: u64) -> Result<(), String> {
        fn page_faults() -> u64 {
            use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            // SAFETY: a counters struct of its own size, filled by the call.
            let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
            c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
                return 0;
            }
            c.PageFaultCount as u64
        }
        let tk0 = Tick::now();
        let ta0 = Instant::now();
        // (A merged take's ranges, many of them the same constants' pages, sorted and joined: the
        // walk sorts and joins a stretch's, `Front::flush_takes`.)
        if ranges.len() > 4 && !ranges.is_sorted() {
            ranges.sort_unstable();
            let mut j = 0;
            for i in 1..ranges.len() {
                if ranges[i].0 <= ranges[j].1 {
                    ranges[j].1 = ranges[j].1.max(ranges[i].1);
                } else {
                    j += 1;
                    ranges[j] = ranges[i];
                }
            }
            ranges.truncate(j + 1);
        }
        let base = MARKS_BASE >> 12;
        // (Lanes: pages the other lane's takes copied into the mirror, read from here: this lane's
        // work from here after those copies, NATIVE-DESIGN.md 7m step d.)
        if self.ex.lanes_active() && !self.win_copy.is_empty() {
            let here = self.ex.cur_lane() as u8;
            let mut need = 0u64;
            for &(p0, p1) in &ranges {
                for w in (p0 >> 4)..=(p1.max(p0 + 1) - 1) >> 4 {
                    if let Some(&(l, v)) = self.win_copy.get(&w) {
                        if l != here {
                            need = need.max(v);
                        }
                    }
                }
            }
            if need > 0 {
                self.ex.lane_wait(1 - self.ex.cur_lane(), need)?;
            }
        }
        // (A window's last look counts when it came after the walk listed this command and after
        // the last passed wait, `LOOK_CLOCK`.)
        let req = at.max(self.look_floor);
        // (`DS_NATIVE_TAKE_OWNERS=1`: the pages the ranges read, and those a take with no look
        // would copy: each page once after `req`, by its allocator.)
        if take_owners() {
            let b = frame_bucket(self.stats.subs_in_frame);
            let now = LOOK_CLOCK.load(Ordering::SeqCst);
            for &(p0, p1) in &ranges {
                if p1 <= p0 {
                    continue;
                }
                let o = crate::engine::owner(p0 << 12);
                let mut blind = 0u64;
                for p in (p0..p1.min(p0 + 65536)).filter(|_| take_owners_blind()) {
                    let c = self.stats.blind_clock.entry(p).or_insert(0);
                    if *c < req {
                        blind += 1;
                        *c = now;
                    }
                }
                let e = self.stats.take_by_owner.entry((o, b)).or_insert([0; 7]);
                e[3] += p1 - p0;
                e[4] += blind;
            }
        }
        let words = ((rdna::kernels::MARK_SPAN_BYTES >> 12) / 64) as usize;
        if self.known.len() != words {
            self.known = vec![0u64; words];
        }
        self.stats.takes += 1;
        let l = looks();
        let mut pages: Vec<u64> = Vec::new();
        // (The write watch taken once a 4 MiB window a stretch of ops, its pages kept in `wdirty`:
        // taken for every command's range, ~14,000 a flip, the takes cost ~480 ms a flip, run
        // -184106.) (A look covers `look_shift` pages' worth, 4 MiB by default: ~2,200 a gameplay
        // flip, ~19% of the executor's time, run -221700; larger looks cost more, `look_shift`.)
        // (The windows due of the whole take first, then one look a run of neighbouring ones: a
        // look a window was ~9% of the executor's thread in heavy views, run -020852, most of it
        // each look's own cost, a lock, the query and its bookkeeping.)
        let sh = look_shift();
        let bw = base >> sh;
        let mut wins: Vec<u64> = Vec::new();
        for &(p0, p1) in &ranges {
            if p0 < base || p1 > base + 64 * words as u64 || p1 <= p0 {
                continue;
            }
            wins.extend((p0 >> sh)..=((p1 - 1) >> sh));
        }
        wins.sort_unstable();
        wins.dedup();
        // (Each window's last look, `Looks::looked`: one after `req` has its pages in `wdirty`
        // already; one under way on the look thread is waited for, its pages coming with it;
        // otherwise the window is claimed and looked at here, with the clock at its claim.)
        let mut due: Vec<(u64, u64)> = Vec::new();
        for &win in &wins {
            let i = (win - bw) as usize;
            let mut waited: Option<Instant> = None;
            let mut spins = 0u32;
            loop {
                let v = l.looked[i].load(Ordering::Acquire);
                if v == LOOKING {
                    let t = *waited.get_or_insert_with(Instant::now);
                    if t.elapsed() > LOOK_WAIT_MAX {
                        let c = LOOK_CLOCK.fetch_add(1, Ordering::SeqCst) + 1;
                        if l.looked[i].compare_exchange(LOOKING, LOOKING_EXEC, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                            static WARNED: AtomicBool = AtomicBool::new(false);
                            if !WARNED.swap(true, Ordering::Relaxed) {
                                crate::warn!("native exec: the look thread's look of window {:#x} still under way after {} ms: taken over by the executor", win << sh << 12, LOOK_WAIT_MAX.as_millis());
                            }
                            due.push((win, c));
                            break;
                        }
                        continue;
                    }
                    spins += 1;
                    if spins < 4096 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                    continue;
                }
                if v > req && v != LOOKING_EXEC {
                    break;
                }
                let c = LOOK_CLOCK.fetch_add(1, Ordering::SeqCst) + 1;
                if l.looked[i].compare_exchange(v, LOOKING_EXEC, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    due.push((win, c));
                    break;
                }
            }
            if let Some(t) = waited {
                self.stats.look_waits += 1;
                self.stats.look_wait_ns += t.elapsed().as_nanos() as u64;
            }
        }
        // (Armed windows: a window whose pages are all still armed was not written since it was
        // armed and looked at once more, `arm_on`.)
        if self.arm_was_on && !due.is_empty() {
            let mut kept = Vec::with_capacity(due.len());
            for &(win, c) in &due {
                if self.win_is_armed(win) {
                    if crate::hosted::all_armed(win << sh << 12, 1u64 << sh << 12) {
                        self.stats.looks_passed += 1;
                        l.looked[(win - bw) as usize].store(c, Ordering::Release);
                        continue;
                    }
                    self.win_set_armed(win, false);
                    if let Some(i) = Self::arm_index(win) {
                        l.quiet[i].store(self.flips as u32 + 1, Ordering::Relaxed);
                        self.win_level[i] = (self.win_level[i] + 1).min(ARM_LEVEL_MAX);
                    }
                    self.stats.arms_lost += 1;
                }
                kept.push((win, c));
            }
            due = kept;
        }
        let tk1 = Tick::now();
        self.stats.take_parts[0] += tk1 - tk0;
        let run_max = if look_runs() { LOOK_RUN_MAX } else { 1 };
        let mut k = 0;
        let mut w = Vec::new();
        while k < due.len() {
            let mut j = k + 1;
            while j < due.len() && due[j].0 == due[j - 1].0 + 1 && j - k < run_max {
                j += 1;
            }
            let (w0, w1) = ((due[k].0 << sh).max(base), ((due[j - 1].0 + 1) << sh).min(base + 64 * words as u64));
            w.clear();
            if super::ww::dirty(w0, w1, &mut w) {
                if self.arm_was_on {
                    self.note_look(w0, w1, &w);
                }
                if take_owners() {
                    let b = frame_bucket(self.stats.subs_in_frame);
                    // (A look of a window looked at before in this flip: the engine wrote it again
                    // between two of the flip's takes when it finds writes.)
                    let f = self.flips;
                    let again = self.stats.look_frame.insert(w0 >> sh, f) == Some(f);
                    let e = self.stats.take_by_owner.entry((crate::engine::owner(w0 << 12), b)).or_insert([0; 7]);
                    e[0] += 1;
                    e[1] += (!w.is_empty()) as u64;
                    e[5] += again as u64;
                    e[6] += (again && !w.is_empty()) as u64;
                }
                wdirty_mark(l, &w, w0, w1);
            } else {
                super::ww::zero_clear(w0 << 12, (w1 - w0) << 12, super::ww::ZC_UNTOLD);
                wdirty_all(l, w0, w1);
                self.stats.take_untold += 1;
            }
            self.stats.take_looks += 1;
            // (The windows' clocks once their pages are in `wdirty`.)
            for &(win, c) in &due[k..j] {
                l.looked[(win - bw) as usize].store(c, Ordering::Release);
            }
            k = j;
        }
        let tk2 = Tick::now();
        self.stats.take_parts[1] += tk2 - tk1;
        for &(p0, p1) in &ranges {
            if p0 < base || p1 > base + 64 * words as u64 || p1 <= p0 {
                continue;
            }
            // (The range's pages written since copied, or never copied: a word at a time.)
            let mut p = p0;
            while p < p1 {
                let i = (p - base) as usize;
                let (wi, bit) = (i / 64, i % 64);
                let n = (64 - bit as u64).min(p1 - p);
                let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << bit };
                let mut want = (l.wdirty[wi].load(Ordering::Acquire) | !self.known[wi]) & m;
                while want != 0 {
                    let b = want.trailing_zeros() as u64;
                    pages.push(base + (wi as u64) * 64 + b);
                    want &= want - 1;
                }
                p += n;
            }
        }
        // (`DS_NATIVE_ALONE_TAKE_CHECK`: the pages to compare after the copies, each with whether it
        // had been copied before, the look marked it, and the write watch marks it now.)
        let mut check: Vec<(u64, bool, bool, bool)> = Vec::new();
        if take_check() > 0 && self.flips >= take_check_from() && self.stats.takes % take_check() == 0 && self.stats.take_checks < 4000 {
            'c: for &(p0, p1) in &ranges {
                if p0 < base || p1 > base + 64 * words as u64 || p1 <= p0 {
                    continue;
                }
                for p in p0..p1 {
                    if check.len() >= 32 {
                        break 'c;
                    }
                    if self.gpu_dirty.overlaps(p, p + 1) || self.dirty_gather.overlaps(p, p + 1) || self.dma_dirty.overlaps(p, p + 1) || !readable(p << 12, PAGE) {
                        continue;
                    }
                    let i = (p - base) as usize;
                    let mut d = Vec::new();
                    let marked = super::ww::peek(p, p + 1, &mut d) && !d.is_empty();
                    check.push((p, self.known[i / 64] & (1 << (i % 64)) != 0, wdirty_bit(p), marked));
                }
            }
        }
        if pages.is_empty() {
            self.stats.take_parts[2] += Tick::now() - tk2;
            if !check.is_empty() {
                self.take_check_now(&check);
            }
            return Ok(());
        }
        pages.sort_unstable();
        pages.dedup();
        // (Lanes: this take's copies, recorded on this lane now, by window: `win_copy`.)
        if self.ex.lanes_active() {
            let (l, v) = (self.ex.cur_lane() as u8, self.ex.lane_next_value(self.ex.cur_lane()));
            let mut last = u64::MAX;
            for &p in &pages {
                if p >> 4 != last {
                    last = p >> 4;
                    self.win_copy.insert(last, (l, v));
                }
            }
        }
        if take_owners() {
            for &p in &pages {
                let b = frame_bucket(self.stats.subs_in_frame);
                self.stats.take_by_owner.entry((crate::engine::owner(p << 12), b)).or_insert([0; 7])[2] += 1;
            }
        }
        let c = LOOK_CLOCK.load(Ordering::SeqCst);
        // (Their written marks cleared a word at a time: a look on the look thread marking one of
        // them again meanwhile is fine, the copies read the page later, on the GPU or below.)
        let (mut cw, mut cm) = (usize::MAX, 0u64);
        for &p in &pages {
            let i = (p - base) as usize;
            self.known[i / 64] |= 1 << (i % 64);
            if i / 64 != cw {
                if cm != 0 {
                    l.wdirty[cw].fetch_and(!cm, Ordering::AcqRel);
                }
                (cw, cm) = (i / 64, 0);
            }
            cm |= 1 << (i % 64);
            let (ci, k) = (i / COPY_CHUNK, i % COPY_CHUNK);
            if self.copied_at.len() <= ci {
                self.copied_at.resize_with(ci + 1, || None);
            }
            self.copied_at[ci].get_or_insert_with(|| vec![0u64; COPY_CHUNK].into_boxed_slice())[k] = c;
        }
        if cm != 0 {
            l.wdirty[cw].fetch_and(!cm, Ordering::AcqRel);
        }
        let tk3 = Tick::now();
        self.stats.take_parts[2] += tk3 - tk2;
        // (A take of 20 ms or more: its parts after the listing timed, the first 80 logged.)
        let ti0 = Instant::now();
        let mut tparts = [Duration::ZERO; 5];
        let mut tcounts = [0u64; 4];
        let mut copies: Vec<(ash::vk::Buffer, u64, u64, u64)> = Vec::new();
        let mut cpu: Vec<u64> = Vec::new();
        let mut gpu_pages = 0u64;
        {
            // (Runs of consecutive pages, one import lookup and one DMA check a run where an import
            // covers it whole: page by page these lookups were a large part of the takes' own
            // ~9% of the executor's thread in heavy views, run -011019.)
            let im = self.imports.as_ref();
            let mut k = 0;
            while k < pages.len() {
                let mut e = k + 1;
                while e < pages.len() && pages[e] == pages[e - 1] + 1 {
                    e += 1;
                }
                let (p0, p1) = (pages[k], pages[e - 1] + 1);
                let whole = im.and_then(|im| im.covering(p0 << 12, (p1 - p0) * PAGE)).filter(|_| !self.dma_dirty.overlaps(p0, p1));
                if let Some((buf, off)) = whole {
                    copies.push((buf, off, p0 << 12, (p1 - p0) * PAGE));
                    gpu_pages += p1 - p0;
                } else {
                    for &p in &pages[k..e] {
                        let a = p << 12;
                        match im.and_then(|im| im.covering(a, PAGE)).filter(|_| !self.dma_dirty.overlaps(p, p + 1)) {
                            Some((buf, off)) => {
                                copies.push((buf, off, a, PAGE));
                                gpu_pages += 1;
                            }
                            None => {
                                super::imports::ask(a);
                                cpu.push(p);
                            }
                        }
                    }
                }
                k = e;
            }
        }
        tparts[0] = ti0.elapsed();
        let tg0 = Instant::now();
        if !copies.is_empty() {
            if copies.iter().any(|&(_, _, a, n)| self.dirty_gather.overlaps(a >> 12, (a + n) >> 12)) {
                let empty = GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: None, lod: None };
                let _ = self.guest_point(empty, None, true);
                self.stats.import_gathers += 1;
            }
            self.stats.take_gpu_pages += gpu_pages;
            self.copies_after_gathers(&copies);
            self.ex.copy_imports(&copies)?;
            if label_overlay() && !self.pending_labels.is_empty() {
                let done = GUEST_V_DONE.load(Ordering::Acquire);
                let mut again: Vec<(u64, u32)> = Vec::new();
                for &(_, _, a, n) in &copies {
                    again.extend(self.pending_labels.range(a..a + n).filter(|(_, e)| e.0 > done).map(|(&x, e)| (x, e.1)));
                }
                if !again.is_empty() {
                    // (After the copies, in the GPU's order.)
                    self.ex.order_why(0);
                    for (x, v) in again {
                        if in_span(x, 4) {
                            self.ex.write(x, &[v])?;
                        }
                    }
                    self.stats.label_overlays += 1;
                }
            }
        }
        tparts[1] = tg0.elapsed();
        if !cpu.is_empty() && cpu.iter().any(|&p| self.gpu_dirty.overlaps(p, p + 1)) {
            self.settle_gathers();
            if cpu.iter().any(|&p| self.needs_drain(p, p + 1)) {
                let r: Vec<(u64, u64)> = cpu.iter().map(|&p| (p, p + 1)).collect();
                self.drain_cause(1, &r);
                self.drain_guest();
            } else {
                self.stats.drains_landed += 1;
            }
        }
        // (Pages still all zeros since their commit (`ww::zero_take`; none the OS marks written
        // now, none with GPU results pending or landed): their mirror filled with zeros on the GPU
        // instead of copied from here, where each such page is read in at a fault, ~2 us a page
        // (runs -061227, -061924), the pending labels written over the fills. After the drain:
        // its landings clear the marks of the pages they wrote.)
        let mut nomark = [0u64; 21];
        let tz0 = Instant::now();
        if super::ww::zero_fill() && !cpu.is_empty() {
            let mut zeros: Vec<(u64, u64)> = Vec::new();
            let mut rest: Vec<u64> = Vec::with_capacity(cpu.len());
            let mut os: Vec<u64> = Vec::new();
            let mut k = 0;
            while k < cpu.len() {
                let mut e = k + 1;
                while e < cpu.len() && cpu[e] == cpu[e - 1] + 1 {
                    e += 1;
                }
                let (p0, p1) = (cpu[k], cpu[e - 1] + 1);
                os.clear();
                let told = crate::mem::written_pages(p0 << 12, p1 << 12, &mut os).is_some();
                let mut oi = 0;
                for &p in &cpu[k..e] {
                    while oi < os.len() && os[oi] >> 12 < p {
                        oi += 1;
                    }
                    let written = oi < os.len() && os[oi] >> 12 == p;
                    let gpu = self.gpu_dirty.overlaps(p, p + 1) || self.dirty_gather.overlaps(p, p + 1) || self.dma_dirty.overlaps(p, p + 1) || self.pending_union.overlaps(p, p + 1);
                    let why = if !told { 0 } else if written { 1 } else if gpu { 2 } else { 3 };
                    let pre = if zero_audit() { super::ww::zero_why(p) } else { None };
                    if told && !written && !gpu && super::ww::zero_take(p) {
                        // (DS_NATIVE_ZERO_AUDIT=1: each such page read here, at the decision. One
                        // holding data is copied instead, and the OS asked again: marked written
                        // now, the title wrote it since the look above; not marked, a write the
                        // marks missed. Reading a page never touched marks it written.)
                        if zero_audit() && readable(p << 12, PAGE) {
                            self.stats.zero_audit[0] += 1;
                            // SAFETY: a readable page of guest memory.
                            let w = unsafe { std::slice::from_raw_parts((p << 12) as *const u32, (PAGE / 4) as usize) };
                            if let Some(i) = w.iter().position(|&x| x != 0) {
                                let mut o2 = Vec::new();
                                let now = crate::mem::written_pages(p << 12, (p + 1) << 12, &mut o2).map(|_| !o2.is_empty());
                                let missed = now != Some(true);
                                let c = if missed { 2 } else { 1 };
                                self.stats.zero_audit[c] += 1;
                                if self.stats.zero_audit[c] <= if missed { 40 } else { 8 } {
                                    let nz = w.iter().filter(|&&x| x != 0).count();
                                    let pa = p << 12;
                                    crate::warn!("native exec: zero audit at flip {}: page {pa:#x} marked zero holds {nz} non-zero dwords at the decision (the first {:#x} at +{:#x}), copied instead; the OS marks it written now {:?} ({}); its allocator {}, its mark before the take {:?} (1 set at a commit), a view window {}; {}", self.flips, w[i], i * 4, now, if missed { "a write the marks missed" } else { "written since the look" }, crate::engine::owner(pa), pre, crate::mem::view_window(pa), crate::mem::describe_host(pa, PAGE));
                                }
                                rest.push(p);
                                continue;
                            }
                        }
                        match zeros.last_mut() {
                            Some(r) if r.0 + r.1 == p << 12 => r.1 += PAGE,
                            _ => zeros.push((p << 12, PAGE)),
                        }
                    } else {
                        self.stats.zero_rej[why] += 1;
                        if why == 3 {
                            if let Some(v) = super::ww::zero_why(p) {
                                nomark[v.min(20) as usize] += 1;
                                self.stats.zero_nomark[v.min(20) as usize] += 1;
                            }
                        }
                        rest.push(p);
                    }
                }
                k = e;
            }
            tparts[2] = tz0.elapsed();
            if !zeros.is_empty() {
                let (tz1, b0) = (Instant::now(), self.ex.mirror.pages);
                self.ex.zero_runs(&zeros)?;
                tparts[3] = tz1.elapsed();
                tcounts[0] = zeros.iter().map(|r| r.1 / PAGE).sum::<u64>();
                tcounts[1] = self.ex.mirror.pages.saturating_sub(b0);
                self.stats.take_zero_pages += zeros.iter().map(|r| r.1 / PAGE).sum::<u64>();
                if label_overlay() && !self.pending_labels.is_empty() {
                    let done = GUEST_V_DONE.load(Ordering::Acquire);
                    let mut again: Vec<(u64, u32)> = Vec::new();
                    for &(a, n) in &zeros {
                        again.extend(self.pending_labels.range(a..a + n).filter(|(_, e)| e.0 > done).map(|(&x, e)| (x, e.1)));
                    }
                    if !again.is_empty() {
                        // (After the fills, in the GPU's order.)
                        self.ex.order_why(0);
                        for (x, v) in again {
                            if in_span(x, 4) {
                                self.ex.write(x, &[v])?;
                            }
                        }
                        self.stats.label_overlays += 1;
                    }
                }
                cpu = rest;
            }
        }
        if !cpu.is_empty() {
            // (Runs of consecutive readable pages, each copied once straight into the staging
            // ring (`upload_guest`), the label overlays written over the copies there. Page by
            // page into zeroed buffers and then into the ring, these copies were ~30% of the
            // executor's samples in the arrival frames that uploads led, run -034051.)
            let mut runs: Vec<(u64, u64)> = Vec::new();
            let mut taken = 0u64;
            let mut k = 0;
            while k < cpu.len() {
                let mut e = k + 1;
                while e < cpu.len() && cpu[e] == cpu[e - 1] + 1 {
                    e += 1;
                }
                let (a, n) = (cpu[k] << 12, (e - k) as u64 * PAGE);
                if readable(a, n) {
                    runs.push((a, n));
                    taken += (e - k) as u64;
                } else {
                    for &p in &cpu[k..e] {
                        if readable(p << 12, PAGE) {
                            match runs.last_mut() {
                                Some(r) if r.0 + r.1 == p << 12 => r.1 += PAGE,
                                _ => runs.push((p << 12, PAGE)),
                            }
                            taken += 1;
                        }
                    }
                }
                k = e;
            }
            self.stats.take_cpu_pages += taken;
            let overlay = label_overlay() && !self.pending_labels.is_empty();
            let done = if overlay { GUEST_V_DONE.load(Ordering::Acquire) } else { 0 };
            let labels = &self.pending_labels;
            let mut overlays = 0u64;
            let mut patch = |g: u64, b: &mut [u8]| {
                if overlay {
                    let end = g + b.len() as u64;
                    for (&x, e) in labels.range(g..end) {
                        if e.0 > done && x + 4 <= end {
                            let o = (x - g) as usize;
                            b[o..o + 4].copy_from_slice(&e.1.to_le_bytes());
                            overlays += 1;
                        }
                    }
                }
            };
            // (A copy of 8 MiB or more taking 20 ms or more: the process's page faults during it
            // and its pages found all zeros, the first 60: 64 MiB in 27-30 ms, ~1.6 us a page,
            // run -061227.)
            let big = taken >= 2048;
            let (pf0, tc) = if big { (page_faults(), Some(Instant::now())) } else { (0, None) };
            // SAFETY: each run's pages were found readable host memory at their guest addresses.
            let (tu0, b1) = (Instant::now(), self.ex.mirror.pages);
            unsafe { self.ex.upload_guest(&runs, &mut patch)? };
            tparts[4] = tu0.elapsed();
            tcounts[2] = taken;
            tcounts[3] = self.ex.mirror.pages.saturating_sub(b1);
            self.stats.label_overlays += overlays;
            if let Some(tc) = tc.filter(|t| t.elapsed() >= Duration::from_millis(20)) {
                let el = tc.elapsed();
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 60 {
                    let pf = page_faults().saturating_sub(pf0);
                    let mut zero = 0u64;
                    for &(a, n) in &runs {
                        for pa in (a..a + n).step_by(PAGE as usize) {
                            if readable(pa, PAGE) && unsafe { std::slice::from_raw_parts(pa as *const u64, (PAGE / 8) as usize) }.iter().all(|&w| w == 0) {
                                zero += 1;
                            }
                        }
                    }
                    crate::info!("native exec: a take's copies at flip {}: {} pages in {} runs from here took {:.1} ms ({:.2} GB/s), the process's page faults meanwhile {}, {} of the pages all zeros; pages without a zero mark by what last changed it (never, marked, cleared by OS takes, looks, host writes, mapping changes, untold looks, landed ranges, landed stamps, guest writes): {:?}", self.flips, taken, runs.len(), el.as_secs_f64() * 1e3, (taken * PAGE) as f64 / el.as_secs_f64() / 1e9, pf, zero, &nomark[..10]);
                }
            }
        }
        self.stats.take_parts[3] += Tick::now() - tk3;
        let all = ta0.elapsed();
        if all >= Duration::from_millis(20) {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 80 {
                let ms = |d: Duration| d.as_secs_f64() * 1e3;
                crate::info!("native exec: a take's parts at flip {}: {:.1} ms in all, {} pages; after the listing: the imports' lookups {:.1} ms, the GPU copies {:.1} ms, the zero decision {:.1} ms, the zero fills {:.1} ms ({} pages, {} mirror pages bound for them), the copies from here {:.1} ms ({} pages, {} mirror pages bound for them)", self.flips, ms(all), pages.len(), ms(tparts[0]), ms(tparts[1]), ms(tparts[2]), ms(tparts[3]), tcounts[0], tcounts[1], ms(tparts[4]), tcounts[2], tcounts[3]);
            }
        }
        if !check.is_empty() {
            self.take_check_now(&check);
        }
        Ok(())
    }

    /// `DS_NATIVE_ALONE_CHANNEL_WATCH`: the watched images' channels (see `channel_watch`).
    fn channel_watch_tick(&mut self) {
        let bases = channel_watch();
        if bases.is_empty() || self.flips % if self.stats.chan_bad { 1 } else { 10 } != 0 {
            return;
        }
        let mut keys: Vec<crate::gpu::images::ImageKey> = self.img.images.keys().filter(|k| bases.contains(&k.base) && k.format == ash::vk::Format::R16G16B16A16_SFLOAT).map(|k| self.img.resolved(k)).collect();
        keys.sort_by_key(|k| (k.base, k.width, k.height, k.layers, k.levels));
        keys.dedup();
        let mut parts = Vec::new();
        let mut bad = false;
        for k in keys {
            let Some(img) = self.img.images.get(&k) else { continue };
            let n = &img.n;
            let len = ::native::exec::Exec::level_bytes(n, 0, 1, 8);
            if len > (64 << 20) {
                continue;
            }
            let Ok(b) = self.ex.read_level(n, 0, 0, 1, len) else { continue };
            let (mut mx, mut sum, mut cnt, mut nonfinite) = ([f32::MIN; 3], [0f64; 3], 0u64, 0u64);
            for t in b.chunks_exact(8) {
                let c: [f32; 3] = [0, 1, 2].map(|i| half_f32(u16::from_le_bytes([t[2 * i], t[2 * i + 1]])));
                if c.iter().any(|v| !v.is_finite()) {
                    nonfinite += 1;
                    continue;
                }
                for i in 0..3 {
                    mx[i] = mx[i].max(c[i]);
                    sum[i] += c[i] as f64;
                }
                cnt += 1;
            }
            let cn = cnt.max(1) as f64;
            if mx[2] > 50.0 {
                bad = true;
            }
            parts.push(format!("{:#x} {}x{}: max {:.3} {:.3} {:.3}, mean {:.4} {:.4} {:.4}, {nonfinite} non-finite", k.base, k.width, k.height, mx[0], mx[1], mx[2], sum[0] / cn, sum[1] / cn, sum[2] / cn));
        }
        if bad && !self.stats.chan_bad {
            self.stats.chan_bad = true;
            request_frame_dump();
            crate::warn!("native exec: channel watch: a blue past 50 at flip {}: a frame dump asked for", self.flips);
        }
        if !parts.is_empty() {
            crate::info!("native exec: channel watch at flip {}: {}", self.flips, parts.join("; "));
        }
    }

    /// `DS_NATIVE_ALONE_LOADS_WATCH`: one dispatch's load words, the record's (from guest memory) and
    /// the mirror's for those the GPU copies (read back: waits for the work so far).
    fn loads_watch_log(&mut self, rec: &[u32], gpu: &[(u32, u64, u32)], cpu: &[(u32, u64, u32)]) {
        let hexf = |v: &[u32]| v.iter().map(|w| format!("{w:08x}({:.4})", f32::from_bits(*w))).collect::<Vec<_>>().join(" ");
        let mut parts = Vec::new();
        for &(at, a, n) in cpu {
            let r: Vec<u32> = (0..n as usize).filter_map(|k| rec.get(at as usize + k).copied()).collect();
            parts.push(format!("guest {a:#x}+{n}: {}", hexf(&r)));
        }
        for &(_, a, n) in gpu {
            let mut b = vec![0u8; 4 * n as usize];
            let m: Vec<u32> = if self.ex.read(a, &mut b).is_ok() { b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() } else { Vec::new() };
            let g: Vec<u32> = if readable(a, 4 * n as u64) { (0..n as u64).map(|k| unsafe { std::ptr::read_volatile((a + 4 * k) as *const u32) }).collect() } else { Vec::new() };
            parts.push(format!("mirror {a:#x}+{n}: {} | guest now: {}", hexf(&m), hexf(&g)));
        }
        crate::info!("native exec: loads watch at executor flip {}: {}", self.flips, parts.join("; "));
    }

    /// `exec_takes`: a record's load words split into those copied from the mirror on the GPU (in
    /// the map window, in pages GPU work wrote since the last drain, not a T#'s) and those read
    /// from guest memory now (`mirror_loads`).
    /// `gpu_loads_check`: a command with GPU loads whose record words (its pointers and descriptors:
    /// the loads the GPU does not read) guest memory holds otherwise now than the walk read them. A
    /// load on the GPU through such a pointer reads where the walk took nothing. Counted by program,
    /// the first 60 logged with the command's GPU loads.
    fn gl_words(&mut self, rec: &[u32], loads: &[(u32, u64, u32)], prog: u64, gl: &[(u64, u32, u64)]) {
        let mut now = [0u32; 64];
        for &(at, a, n) in loads {
            let a = a & !3;
            let at = at as usize;
            let n = (n as usize).min(rec.len().saturating_sub(at)).min(now.len());
            if n == 0 || !readable(a, 4 * n as u64) {
                continue;
            }
            unsafe { std::ptr::copy_nonoverlapping(a as *const u32, now.as_mut_ptr(), n) };
            let was = &rec[at..at + n];
            if (0..n).all(|k| now[k] == was[k]) {
                continue;
            }
            *self.stats.gl_words_by_prog.entry(prog).or_insert(0) += 1;
            self.stats.gl_words += 1;
            if self.stats.gl_words_logged < 60 {
                self.stats.gl_words_logged += 1;
                let g: Vec<String> = gl.iter().take(6).map(|&(x, m, _)| format!("{x:#x}+{m}")).collect();
                let diff: Vec<String> = (0..n).filter(|&j| now[j] != was[j]).take(6).map(|j| format!("{j}: {:#x} -> {:#x}", was[j], now[j])).collect();
                crate::info!("native exec: GPU loads: program {prog:016x} at flip {}: its record's load {a:#x}+{n} dwords (allocator {}) changed since the walk ({}); its GPU loads as the walk took them: {}", self.flips, crate::engine::owner(a), diff.join(", "), g.join(" "));
            }
        }
    }

    /// `late_words_on`: a record's load words compared with guest memory now, a changed load sorted
    /// by why (see there).
    fn late_words(&mut self, rec: &[u32], loads: &[(u32, u64, u32)], h: u64, prog: u64) {
        let base = MARKS_BASE >> 12;
        let mut now = [0u32; 64];
        for &(at, a, n) in loads {
            let a = a & !3;
            let at = at as usize;
            let n = (n as usize).min(rec.len().saturating_sub(at)).min(now.len());
            if n == 0 || !readable(a, 4 * n as u64) {
                continue;
            }
            unsafe { std::ptr::copy_nonoverlapping(a as *const u32, now.as_mut_ptr(), n) };
            let was = &rec[at..at + n];
            let Some(k) = (0..n).find(|&k| now[k] != was[k]) else { continue };
            let (p0, p1) = (a >> 12, ((a + 4 * n as u64 - 1) >> 12) + 1);
            let landed = (p0..p1).any(|p| p >= base && landed_after(&self.landed_at, &self.landed_pg, (p - base) as usize, h));
            let owner = crate::engine::owner(a);
            let e = self.stats.late_by_owner.entry(owner).or_insert([0; 5]);
            e[0] += 1;
            if landed {
                e[1] += 1;
                continue;
            }
            let mut d = Vec::new();
            let after_look = super::ww::peek(p0, p1, &mut d) && !d.is_empty();
            // (Neither landed nor marked: copied by a take after the hand-over (the CPU wrote it, a
            // look saw it), or else unexplained: a GPU landing the stamps missed.)
            let copied = !after_look
                && (p0..p1).any(|p| {
                    p >= base && {
                        let i = (p - base) as usize;
                        self.copied_at.get(i / COPY_CHUNK).and_then(|c| c.as_ref()).is_some_and(|c| c[i % COPY_CHUNK] > h)
                    }
                });
            let kind = if after_look { 3 } else if copied { 2 } else { 4 };
            e[kind] += 1;
            if kind == 4 && self.stats.late_unexplained_logged < 60 {
                self.stats.late_unexplained_logged += 1;
                let gd = self.gpu_dirty.overlaps(p0, p1);
                let blk = (p0..p1).any(|p| p >= base && self.landed_at.get(((p - base) >> LANDED_SHIFT) as usize).is_some_and(|&c| c > h));
                let ever = (p0..p1).any(|p| {
                    p >= base && {
                        let i = (p - base) as usize;
                        self.landed_pg.get(i / COPY_CHUNK).and_then(|c| c.as_ref()).is_some_and(|c| c[i % COPY_CHUNK] > 0)
                    }
                });
                crate::info!("native exec: late words unexplained: flip {}, program {prog:016x}, load {a:#x}+{n} dwords (allocator {owner}): dword {k} {:#x} at the walk, {:#x} now; not landed after the hand-over, not copied since, not marked; GPU-written since the last drain {gd}, its block stamped after the hand-over {blk}, its page ever stamped {ever}", self.flips, was[k], now[k]);
            }
            if after_look && self.stats.late_words_logged < 60 {
                self.stats.late_words_logged += 1;
                crate::info!("native exec: late words: flip {}, program {prog:016x}, load {a:#x}+{n} dwords (allocator {owner}): dword {k} {:#x} at the walk, {:#x} now; its page written after the take's last look of its window", self.flips, was[k], now[k]);
            }
        }
    }

    /// The loads whose words may differ from the record's (`load_filter`): those on a page the takes
    /// copied after the look clock `h` of their submission's hand-over (a CPU write after the
    /// records' words were read), and those outside the takes' window. A page copied no later than
    /// `h` was read by the walk as it was then or later. Reading every load again from guest
    /// memory was ~8% of the executor's thread standing at Sec01's start (run -223424).
    fn loads_changed(&mut self, loads: &[(u32, u64, u32)], h: u64) -> Vec<(u32, u64, u32)> {
        // (`reread_cpu` off: only the GPU's write-backs landed after the hand-over count.)
        let cpu_too = reread_cpu();
        if (cpu_too && !load_filter()) || loads.is_empty() {
            return loads.to_vec();
        }
        let n0 = loads.len() as u64;
        let copied = &self.copied_at;
        let base = MARKS_BASE >> 12;
        let (landed, landed_pg) = (&self.landed_at, &self.landed_pg);
        let changed = |p: u64| -> bool {
            let i = (p - base) as usize;
            (cpu_too && copied.get(i / COPY_CHUNK).and_then(|c| c.as_ref()).is_some_and(|c| c[i % COPY_CHUNK] > h)) || landed_after(landed, landed_pg, i, h)
        };
        // (The last page's answer kept: a record's loads lie in one to three pages.)
        let mut memo = (u64::MAX, false);
        let kept: Vec<(u32, u64, u32)> = loads.iter().copied().filter(|&(_, a, n)| {
            let a = a & !3;
            if n == 0 {
                return false;
            }
            let len = 4 * n as u64;
            if !in_window(a, len) {
                return true;
            }
            (a >> 12..=(a + len - 1) >> 12).any(|p| {
                if memo.0 != p {
                    memo = (p, changed(p));
                }
                memo.1
            })
        }).collect();
        self.stats.loads_skipped += n0 - kept.len() as u64;
        self.stats.loads_kept += kept.len() as u64;
        kept
    }

    /// Pages the GPU's write-backs (gathers, range write-backs, CP writes, DMA copies) have changed
    /// in guest memory, stamped on the takes' copy clock (`loads_changed`): the write watch does
    /// not see them, and a record's words read before they landed are stale.
    fn stamp_landed(&mut self, p: &Pages) {
        // (Pages the GPU's results landed in are no longer zeros since their commit.)
        for (&a, &b) in &p.0 {
            super::ww::zero_clear(a << 12, b.saturating_sub(a) << 12, super::ww::ZC_STAMP);
        }
        if p.is_empty() || !(load_filter() || late_words_on() || landed_on()) {
            return;
        }
        let c = LOOK_CLOCK.fetch_add(1, Ordering::SeqCst) + 1;
        let base = MARKS_BASE >> 12;
        let end = base + (rdna::kernels::MARK_SPAN_BYTES >> 12);
        self.landed_init();
        for (&a, &b) in &p.0 {
            let (a, b) = (a.max(base), b.min(end));
            if b <= a {
                continue;
            }
            self.stats.landed_pages[1] += b - a;
            for blk in (a - base) >> LANDED_SHIFT..=(b - 1 - base) >> LANDED_SHIFT {
                self.landed_at[blk as usize] = c;
            }
            if !self.landed_pg.is_empty() {
                for i in (a - base) as usize..(b - base) as usize {
                    self.landed_pg[i / COPY_CHUNK].get_or_insert_with(|| vec![0u64; COPY_CHUNK].into_boxed_slice())[i % COPY_CHUNK] = c;
                }
            }
        }
    }

    /// `landed_exact`: the pages a gather's records wrote dwords into (absolute page numbers)
    /// stamped as landed, each with its block.
    fn stamp_landed_pages(&mut self, pages: &[u64]) {
        super::ww::zero_clear_pages(pages.iter().copied(), super::ww::ZC_STAMP);
        if pages.is_empty() || !(load_filter() || late_words_on() || landed_on()) {
            return;
        }
        let c = LOOK_CLOCK.fetch_add(1, Ordering::SeqCst) + 1;
        let base = MARKS_BASE >> 12;
        let end = base + (rdna::kernels::MARK_SPAN_BYTES >> 12);
        self.landed_init();
        for &p in pages {
            if p < base || p >= end {
                continue;
            }
            let i = (p - base) as usize;
            self.landed_at[i >> LANDED_SHIFT] = c;
            self.landed_pg[i / COPY_CHUNK].get_or_insert_with(|| vec![0u64; COPY_CHUNK].into_boxed_slice())[i % COPY_CHUNK] = c;
        }
        self.stats.landed_pages[0] += pages.len() as u64;
    }

    /// The landed stamps made at their first use: each block's, and with `landed_exact` the
    /// chunks of each page's.
    fn landed_init(&mut self) {
        if self.landed_at.is_empty() {
            let (base, end) = (MARKS_BASE >> 12, (MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES) >> 12);
            self.landed_at = vec![0u64; ((end - base) >> LANDED_SHIFT) as usize];
            if landed_exact() {
                self.landed_pg = (0..((end - base) as usize).div_ceil(COPY_CHUNK)).map(|_| None).collect();
            }
        }
    }

    /// Armed windows: the window index of take window `win` (absolute, `look_shift` pages) in the
    /// map's window, or None.
    fn arm_index(win: u64) -> Option<usize> {
        let sh = look_shift();
        let (b, e) = ((MARKS_BASE >> 12) >> sh, ((MARKS_BASE + rdna::kernels::MARK_SPAN_BYTES) >> 12) >> sh);
        (win >= b && win < e).then(|| (win - b) as usize)
    }

    fn win_is_armed(&self, win: u64) -> bool {
        Self::arm_index(win).is_some_and(|i| looks().armed[i / 64].load(Ordering::Relaxed) >> (i % 64) & 1 != 0)
    }

    fn win_set_armed(&mut self, win: u64, on: bool) {
        if let Some(i) = Self::arm_index(win) {
            let w = &looks().armed[i / 64];
            if on {
                w.fetch_or(1 << (i % 64), Ordering::Relaxed);
            } else {
                w.fetch_and(!(1 << (i % 64)), Ordering::Relaxed);
            }
        }
    }

    /// Armed windows: every window armed disarmed (runs of neighbours together), their quiet started
    /// again.
    fn disarm_all(&mut self) {
        self.disarm_q.clear();
        let sh = look_shift();
        let base_win = (MARKS_BASE >> 12) >> sh;
        let now = self.flips as u32 + 1;
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (wi, w) in looks().armed.iter().enumerate() {
            let mut m = w.swap(0, Ordering::Relaxed);
            while m != 0 {
                let b = m.trailing_zeros() as u64;
                m &= m - 1;
                let win = base_win + wi as u64 * 64 + b;
                match runs.last_mut() {
                    Some(l) if l.1 == win => l.1 = win + 1,
                    _ => runs.push((win, win + 1)),
                }
            }
        }
        for (w0, w1) in runs {
            crate::hosted::disarm(w0 << sh << 12, (w1 - w0) << sh << 12);
            self.stats.disarms += w1 - w0;
            for win in w0..w1 {
                if let Some(i) = Self::arm_index(win) {
                    looks().quiet[i].store(now, Ordering::Relaxed);
                }
            }
        }
    }

    /// The arming brake's disarm (2026-12-06): the armed runs (neighbouring armed windows, in pieces
    /// of 64) that hold or touch a window of the storm's latest faults (read from the host's ring
    /// without taking them, `hosted::recent_fault_pages`) are queued and disarmed under the arming
    /// budget a flip (`disarm_some`); the other armed windows stay armed. With no fault located,
    /// every armed run. Every armed window disarmed at once took 16-82 ms of a flip at the
    /// scripts' teleports, ~6,000 windows each time (run -031144). Returns the windows queued and
    /// the faulted windows located.
    fn disarm_storm(&mut self, df: u64) -> (u64, usize) {
        let sh = look_shift();
        let base_win = (MARKS_BASE >> 12) >> sh;
        let mut pages = Vec::new();
        crate::hosted::recent_fault_pages(df.min(1 << 16) as usize, &mut pages);
        let mut hot: Vec<u64> = pages.iter().map(|&p| (p >> 12) >> sh).collect();
        hot.sort_unstable();
        hot.dedup();
        let mut runs: Vec<(u64, u64)> = Vec::new();
        for (wi, w) in looks().armed.iter().enumerate() {
            let mut m = w.load(Ordering::Relaxed);
            while m != 0 {
                let b = m.trailing_zeros() as u64;
                m &= m - 1;
                let win = base_win + wi as u64 * 64 + b;
                match runs.last_mut() {
                    Some(l) if l.1 == win => l.1 = win + 1,
                    _ => runs.push((win, win + 1)),
                }
            }
        }
        // (A run is the storm's when a faulted window lies in it or next to it: the title's writes
        // go on into the run's armed rest.)
        let touches = |r: &(u64, u64)| {
            let k = hot.partition_point(|&h| h + 1 < r.0);
            k < hot.len() && hot[k] <= r.1
        };
        let pick: Vec<(u64, u64)> = if hot.is_empty() { runs } else { runs.into_iter().filter(|r| touches(r)).collect() };
        let mut q = Vec::new();
        for (w0, w1) in pick {
            let mut a = w0;
            while a < w1 {
                let b = (a + 64).min(w1);
                q.push((a, b));
                a = b;
            }
        }
        let queued = q.iter().map(|r| r.1 - r.0).sum();
        q.reverse();
        self.disarm_q = q;
        self.disarm_some();
        (queued, hot.len())
    }

    /// The brake's queued disarms (`disarm_storm`), lowest first, under the arming budget a flip
    /// (one piece at least): their looks' bits cleared first, as `disarm_all` does.
    fn disarm_some(&mut self) {
        let sh = look_shift();
        let now = self.flips as u32 + 1;
        let (t, budget) = (Instant::now(), arm_budget());
        let mut first = true;
        while let Some(&(w0, w1)) = self.disarm_q.last() {
            if !first && !budget.is_zero() && t.elapsed() >= budget {
                break;
            }
            first = false;
            self.disarm_q.pop();
            for win in w0..w1 {
                self.win_set_armed(win, false);
            }
            crate::hosted::disarm(w0 << sh << 12, (w1 - w0) << sh << 12);
            self.stats.disarms += w1 - w0;
            for win in w0..w1 {
                if let Some(i) = Self::arm_index(win) {
                    looks().quiet[i].store(now, Ordering::Relaxed);
                }
            }
        }
    }

    /// Armed windows: a look over pages [w0, w1) found `written` (sorted pages): each window's quiet
    /// count kept.
    fn note_look(&mut self, w0: u64, w1: u64, written: &[u64]) {
        if !self.arm_was_on {
            return;
        }
        let sh = look_shift();
        for win in (w0 >> sh)..=((w1.max(w0 + 1) - 1) >> sh) {
            let Some(i) = Self::arm_index(win) else { continue };
            let (p0, p1) = (win << sh, (win + 1) << sh);
            let k = written.partition_point(|&p| p < p0);
            let hit = k < written.len() && written[k] < p1;
            let now = self.flips as u32 + 1;
            let q = &looks().quiet[i];
            if hit || q.load(Ordering::Relaxed) == 0 {
                q.store(now, Ordering::Relaxed);
            }
        }
    }

    /// Armed windows at each flip (`arm_on`): every 16 flips the quiet windows of the targets armed
    /// through the host (runs of neighbours together), then looked at once more (a write between
    /// their last look and the arming is taken then); switched off, every window armed disarmed.
    /// `DS_NATIVE_GPU_PRIVATE`: every 16 flips, the MiBs of the written-bit map's span the engine
    /// map gives to the named GPU-type allocators (their IDs read again every 256 flips), and the
    /// held region's words of those that changed written in the GPU's order (`Exec::held_fill`):
    /// set, the MiB's stores set no marks from the work after it; cleared, they mark again (the
    /// MiB left those allocators: its unmarked words were theirs). A census line every 608 flips.
    /// `clear_hold`: the clears' MiBs held with them, and at the flip after a read of a held one or
    /// a change of steady play.
    fn private_flip(&mut self) {
        let clears = clear_hold() > 0 && exact_wb();
        let mut turned = false;
        if clears {
            let d = self.stats.draws.saturating_sub(self.clear_draws_at);
            self.clear_draws_at = self.stats.draws;
            // (Steady play ends at 8 flips in a row of fewer: one light flip, as at the level
            // load's flip 2593 in -112951, is no loading screen.)
            if d >= 500 {
                self.clear_play += 1;
                self.clear_light = 0;
            } else {
                self.clear_light += 1;
                if self.clear_light >= 8 {
                    self.clear_play = 0;
                }
            }
            let open = self.clear_play >= clear_hold();
            turned = open != self.clear_open;
            self.clear_open = open;
        }
        let reads = CLEAR_HELD_READS.load(Ordering::Relaxed);
        if !(gpu_private_on() || clears) || !exact_wb() || (self.flips % 16 != 0 && reads == self.clear_reads_seen && !turned) {
            return;
        }
        self.clear_reads_seen = reads;
        if self.private_ids_at == 0 || self.flips >= self.private_ids_at + 256 {
            let names = gpu_private_names();
            let (mut ids, mut gpu) = ([false; 256], [false; 256]);
            for a in crate::engine::allocators() {
                if a.mtype == 2 && a.id != 0 {
                    gpu[a.id as usize] = true;
                    if names.iter().any(|n| a.name.starts_with(n.as_str())) {
                        ids[a.id as usize] = true;
                    }
                }
            }
            self.private_ids = ids;
            self.clear_gpu_ids = gpu;
            self.private_ids_at = self.flips.max(1);
        }
        let n = (rdna::kernels::MARK_SPAN_BYTES >> 20) as usize;
        if self.private_mibs.len() != n / 64 {
            self.private_mibs = vec![0; n / 64];
        }
        let mut now = vec![0u64; n / 64];
        for m in 0..n {
            if self.private_ids[crate::engine::owner(MARKS_BASE + ((m as u64) << 20)) as usize] {
                now[m / 64] |= 1 << (m % 64);
            }
        }
        // (`clear_hold`: in steady play, the whole MiBs of the clears' ranges cleared at 64 flips
        // or more and at one of the last 32, a GPU-type allocator's still and as when cleared, not
        // the cull counts' array's, none of the range read by the front.)
        let mut clear_held = 0u32;
        if clears {
            let f = self.flips;
            self.clear_ranges.retain(|_, e| f.saturating_sub(e.2) <= 256);
            let read = |m: u64| CLEAR_READ_MIBS[(m / 64) as usize].load(Ordering::Relaxed) >> (m % 64) & 1 != 0;
            if turned {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 40 {
                    crate::info!("native exec: the title's buffer clears (DS_NATIVE_CLEAR_HOLD): steady play {} at flip {f}", if self.clear_open { "begun, their holds on" } else { "ended, their holds off" });
                }
            }
            // (A range read in part: every MiB it touches taken as read, overlapping ranges so too.)
            loop {
                let mut more = false;
                for (&a, e) in &self.clear_ranges {
                    let (m0, m1) = ((a - MARKS_BASE) >> 20, (a + e.0 - 1 - MARKS_BASE) >> 20);
                    if (m0..=m1).any(read) && !(m0..=m1).all(read) {
                        for m in m0..=m1 {
                            let (w, b) = ((m / 64) as usize, 1u64 << (m % 64));
                            CLEAR_READ_MIBS[w].fetch_or(b, Ordering::Relaxed);
                            CLEAR_WATCH[w].fetch_and(!b, Ordering::Relaxed);
                        }
                        more = true;
                    }
                }
                if !more {
                    break;
                }
            }
            let (ca, cn) = crate::cullread::array_range();
            let mut held = vec![0u64; 512];
            if self.clear_open {
                for (&a, e) in &self.clear_ranges {
                    if e.1 < 64 || f.saturating_sub(e.2) > 32 || !self.clear_gpu_ids[e.3 as usize] {
                        continue;
                    }
                    let (m0, m1) = ((a - MARKS_BASE + (1 << 20) - 1) >> 20, (a + e.0 - MARKS_BASE) >> 20);
                    for m in m0..m1.min(n as u64) {
                        let ma = MARKS_BASE + (m << 20);
                        let cull = ca != 0 && ma < ca + cn && ca < ma + (1 << 20);
                        if !read(m) && !cull && crate::engine::owner(ma) == e.3 {
                            held[(m / 64) as usize] |= 1 << (m % 64);
                            now[(m / 64) as usize] |= 1 << (m % 64);
                        }
                    }
                }
            }
            for (i, w) in held.iter().enumerate() {
                CLEAR_HELD[i].store(*w, Ordering::Relaxed);
                clear_held += w.count_ones();
            }
        }
        // (Runs of MiBs that changed the same way.)
        let bit = |v: &[u64], m: usize| v[m / 64] >> (m % 64) & 1 != 0;
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        let mut m = 0;
        while m < n {
            let on = bit(&now, m);
            if on == bit(&self.private_mibs, m) {
                m += 1;
                continue;
            }
            let mut e = m + 1;
            while e < n && bit(&now, e) == on && bit(&self.private_mibs, e) != on {
                e += 1;
            }
            runs.push((m, e, on));
            m = e;
        }
        let (mut set, mut cleared) = (0usize, 0usize);
        for &(m0, m1, on) in &runs {
            // (A MiB is 256 pages: 8 words of the held region.)
            if let Err(err) = self.ex.held_fill((m0 * 8) as u32, ((m1 - m0) * 8) as u32, if on { u32::MAX } else { 0 }) {
                crate::warn!("native exec: GPU-private memory: the held region not written: {err}");
                return;
            }
            if on {
                set += m1 - m0;
            } else {
                cleared += m1 - m0;
            }
        }
        if !runs.is_empty() {
            for (i, w) in now.iter().enumerate() {
                ::native::exec::PRIVATE_MIBS[i].store(*w, Ordering::Relaxed);
            }
            ::native::exec::PRIVATE_BASE.store(MARKS_BASE, Ordering::Relaxed);
            self.private_mibs = now;
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 40 {
                let held: u32 = self.private_mibs.iter().map(|w| w.count_ones()).sum();
                crate::info!("native exec: GPU-private memory (DS_NATIVE_GPU_PRIVATE {:?}) at flip {}: {set} MiB held, {cleared} released in {} runs; {held} MiB held now, {clear_held} of them for the title's buffer clears (DS_NATIVE_CLEAR_HOLD)", gpu_private_names(), self.flips, runs.len());
            }
        }
        if gpu_private_watch() && self.flips % 256 == 0 {
            if self.private_armed.len() != n / 64 {
                self.private_armed = vec![0; n / 64];
            }
            let (mut touched, mut armed, mut failed) = (0u64, 0u64, 0u64);
            for m in 0..n {
                let (held, was) = (bit(&self.private_mibs, m), bit(&self.private_armed, m));
                if !held && !was {
                    continue;
                }
                let a = MARKS_BASE + ((m as u64) << 20);
                if was {
                    // (64 pages a word of armed bits.)
                    let t: u32 = (0..4u64).map(|k| (!crate::hosted::armed_word(a + (k << 18))).count_ones()).sum();
                    touched += t as u64;
                    if CLEAR_HELD[m / 64].load(Ordering::Relaxed) >> (m % 64) & 1 != 0 {
                        CLEAR_TOUCHED.fetch_add(t as u64, Ordering::Relaxed);
                    }
                    if !held {
                        crate::hosted::disarm(a, 1 << 20);
                        self.private_armed[m / 64] &= !(1 << (m % 64));
                        continue;
                    }
                    if t == 0 {
                        continue;
                    }
                }
                if self.arm_targets[crate::engine::owner(a) as usize] {
                    continue;
                }
                match crate::hosted::arm_noaccess(a, 1 << 20) {
                    Ok(()) => {
                        self.private_armed[m / 64] |= 1 << (m % 64);
                        armed += 1;
                    }
                    Err(e) => {
                        failed += 1;
                        if PRIVATE_TOUCHED[2].load(Ordering::Relaxed) + failed <= 4 {
                            crate::info!("native exec: GPU-private memory: MiB {a:#x} not armed against access: {e}");
                        }
                    }
                }
            }
            PRIVATE_TOUCHED[0].fetch_add(touched, Ordering::Relaxed);
            PRIVATE_TOUCHED[1].fetch_add(armed, Ordering::Relaxed);
            PRIVATE_TOUCHED[2].fetch_add(failed, Ordering::Relaxed);
            if touched > 0 {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 40 {
                    crate::info!("native exec: GPU-private memory at flip {}: {touched} held pages touched by the CPU in the last 256 flips; {armed} MiB armed again (DS_NATIVE_GPU_PRIVATE_WATCH)", self.flips);
                }
            }
        }
        if self.flips % 608 == 0 {
            let held: u32 = self.private_mibs.iter().map(|w| w.count_ones()).sum();
            if clears {
                let count = |v: &[AtomicU64; 512]| v.iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum::<u32>();
                crate::info!("native exec: the title's buffer clears (DS_NATIVE_CLEAR_HOLD) at flip {}: {clear_held} MiB held, {} ranges known, {} MiB watched for the front's reads, {} taken as read by the front (never held); {} reads of held MiBs by the front so far{}", self.flips, self.clear_ranges.len(), count(&CLEAR_WATCH), count(&CLEAR_READ_MIBS), CLEAR_HELD_READS.load(Ordering::Relaxed), if gpu_private_watch() { format!(", {} of their pages touched by the CPU (the watch)", CLEAR_TOUCHED.load(Ordering::Relaxed)) } else { String::new() });
                if self.flips % 1216 == 0 {
                    let mut v: Vec<(u64, u64, bool)> = self.clear_ranges.iter().filter(|(_, e)| e.0 >= 1 << 20).map(|(&a, e)| (a, e.0, (((a - MARKS_BASE) >> 20)..=((a + e.0 - 1 - MARKS_BASE) >> 20)).any(|m| CLEAR_HELD[(m / 64) as usize].load(Ordering::Relaxed) >> (m % 64) & 1 != 0))).collect();
                    v.sort_by_key(|x| std::cmp::Reverse(x.1));
                    crate::info!("native exec: the title's buffer clears: their ranges of a MiB or more: {}", v.iter().take(12).map(|(a, n, h)| format!("{a:#x}+{n:#x}{}", if *h { " held" } else { "" })).collect::<Vec<_>>().join(", "));
                }
            }
            crate::info!("native exec: GPU-private memory at flip {}: {held} MiB held; so far {} pages uploaded into them from guest memory, {} reads of guest memory there by the walk and the records (DS_NATIVE_GPU_PRIVATE){}", self.flips, ::native::exec::PRIVATE_UPLOADS.load(Ordering::Relaxed), ::native::exec::PRIVATE_READS.load(Ordering::Relaxed), if gpu_private_watch() { format!("; the watch: {} held pages touched by the CPU, {} MiB armings, {} failed", PRIVATE_TOUCHED[0].load(Ordering::Relaxed), PRIVATE_TOUCHED[1].load(Ordering::Relaxed), PRIVATE_TOUCHED[2].load(Ordering::Relaxed)) } else { String::new() });
            let sites = ::native::exec::private_sites();
            if !sites.is_empty() {
                let names = crate::engine::names();
                crate::info!("native exec: GPU-private memory: the uploads into held MiBs by their caller: {}", sites.iter().map(|(s, p, g, n)| format!("{s} {p} pages (the first {g:#x}+{n:#x}, {})", names.get(&crate::engine::owner(*g)).cloned().unwrap_or_else(|| "?".into()))).collect::<Vec<_>>().join("; "));
            }
        }
    }

    fn arm_flip(&mut self) {
        if !arm_on() {
            if self.arm_was_on {
                self.arm_was_on = false;
                ARM_IS_ON.store(false, Ordering::Relaxed);
                self.disarm_all();
                looks().quiet.iter().for_each(|q| q.store(0, Ordering::Relaxed));
                self.win_level.iter_mut().for_each(|l| *l = 0);
                crate::info!("native exec: armed windows off: {} disarmed", self.stats.disarms);
            }
            return;
        }
        let sh = look_shift();
        let nwin = ((rdna::kernels::MARK_SPAN_BYTES >> 12) >> sh) as usize;
        let l = looks();
        if !self.arm_was_on {
            self.arm_was_on = true;
            ARM_IS_ON.store(true, Ordering::Relaxed);
            if self.win_level.len() != nwin {
                self.win_level = vec![0u8; nwin];
            }
            crate::info!("native exec: armed windows on");
        }
        // (The CPU-type heap's arming switched: everything disarmed and the targets made again at
        // this round, so an A/B's phases each start from the same state.)
        if arm_cpu_on() != self.arm_cpu_was {
            self.arm_cpu_was = arm_cpu_on();
            self.disarm_all();
            l.quiet.iter().for_each(|q| q.store(0, Ordering::Relaxed));
            self.win_level.iter_mut().for_each(|l| *l = 0);
            self.arm_rounds = 0;
        }
        if !self.disarm_q.is_empty() {
            self.disarm_some();
        }
        if self.flips % 16 != 0 {
            return;
        }
        self.arm_rounds += 1;
        // (The brake: the title rewriting armed memory, `ARM_FAULT_BRAKE`.)
        let f = crate::hosted::armed_faults();
        let df = f.saturating_sub(self.arm_faults_seen);
        self.arm_faults_seen = f;
        if arm_census() {
            let mut got = Vec::new();
            let whole = crate::hosted::drain_faults(&mut got);
            self.stats.arm_fault_peak = self.stats.arm_fault_peak.max(df);
            for &(page, _, rip) in &got {
                *self.stats.arm_fault_owner.entry(crate::engine::owner(page)).or_insert(0) += 1;
                *self.stats.arm_fault_rip.entry(rip).or_insert(0) += 1;
            }
            if self.flips % 640 == 0 {
                let names = crate::engine::names();
                let mut o: Vec<(u8, u64)> = self.stats.arm_fault_owner.drain().collect();
                o.sort_by_key(|e| std::cmp::Reverse(e.1));
                let mut r: Vec<(u64, u64)> = self.stats.arm_fault_rip.drain().collect();
                r.sort_by_key(|e| std::cmp::Reverse(e.1));
                let n: u64 = o.iter().map(|e| e.1).sum();
                crate::info!("native exec: armed windows' faults in the last 640 flips: {n}, at most {} in a round of 16 ({}armed now {}); by owner: {}; by instruction: {}", std::mem::take(&mut self.stats.arm_fault_peak), if whole { "" } else { "the ring overflowed, " }, l.armed.iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum::<u32>(), o.iter().take(10).map(|(k, c)| format!("{} {c}", names.get(k).cloned().unwrap_or_else(|| format!("owner {k}")))).collect::<Vec<_>>().join(", "), r.iter().take(16).map(|(k, c)| format!("{} {c}", if (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(k) { crate::exception::describe_guest(*k) } else { crate::exception::host_symbol(*k) })).collect::<Vec<_>>().join(", "));
            }
        }
        if df > arm_brake() {
            self.arm_pause_until = self.flips + arm_pause();
            let before = self.stats.disarms;
            let (queued, hot) = self.disarm_storm(df);
            self.stats.arm_brakes += 1;
            if self.stats.arm_brakes <= 16 {
                crate::info!("native exec: armed windows: {df} faults on armed pages in the last 16 flips: {hot} windows of theirs located, {queued} armed windows of their runs to disarm ({} at once, the rest under the arming budget a flip), none armed until flip {}", self.stats.disarms - before, self.arm_pause_until);
            }
        }
        if self.flips < self.arm_pause_until {
            return;
        }
        if self.arm_rounds % 8 == 1 {
            self.arm_targets = [false; 256];
            for a in crate::engine::allocators() {
                // (The CPU-type heap only with `arm_cpu_on`.)
                let cpu_heap = a.mtype == 1 && a.name.starts_with("HeapAllocator") && arm_cpu_on();
                if cpu_heap || (a.mtype == 2 && (a.name.starts_with("PageAllocator") || a.name.starts_with("HeapAllocator") || a.name.starts_with("BucketAllocator"))) {
                    self.arm_targets[a.id as usize] = true;
                }
            }
        }
        let base_win = (MARKS_BASE >> 12) >> sh;
        // (Runs of neighbouring quiet windows of the targets, not armed, 64 windows at most a run.)
        let mut runs: Vec<(u64, u64)> = Vec::new();
        let now = self.flips as u32 + 1;
        for i in 0..nwin {
            let q = l.quiet[i].load(Ordering::Relaxed);
            if q == 0 || now.saturating_sub(q) < ARM_QUIET_FLIPS << self.win_level[i] || l.armed[i / 64].load(Ordering::Relaxed) >> (i % 64) & 1 != 0 {
                continue;
            }
            let win = base_win + i as u64;
            if !self.arm_targets[crate::engine::owner(win << sh << 12) as usize] {
                continue;
            }
            match runs.last_mut() {
                Some(l) if l.1 == win && l.1 - l.0 < 64 => l.1 = win + 1,
                _ => runs.push((win, win + 1)),
            }
        }
        let (t_arm, budget, arms0) = (Instant::now(), arm_budget(), self.stats.arms);
        for (w0, w1) in runs {
            if !budget.is_zero() && t_arm.elapsed() >= budget {
                self.stats.arm_cut += 1;
                break;
            }
            let (a, n) = (w0 << sh << 12, (w1 - w0) << sh << 12);
            if !readable(a, n) {
                for win in w0..w1 {
                    if let Some(i) = Self::arm_index(win) {
                        l.quiet[i].store(now, Ordering::Relaxed);
                    }
                }
                continue;
            }
            match crate::hosted::arm(a, n) {
                Ok(()) => {
                    for win in w0..w1 {
                        self.win_set_armed(win, true);
                    }
                    self.stats.arms += w1 - w0;
                    // (Looked at once more: a write between the last look and the arming is taken
                    // as a take's would be.)
                    let (p0, p1) = (w0 << sh, w1 << sh);
                    let mut w = Vec::new();
                    let told = super::ww::dirty(p0, p1, &mut w);
                    if told && !w.is_empty() {
                        for win in w0..w1 {
                            let (q0, q1) = (win << sh, (win + 1) << sh);
                            let k = w.partition_point(|&p| p < q0);
                            if k < w.len() && w[k] < q1 {
                                if let Some(i) = Self::arm_index(win) {
                                    l.quiet[i].store(now, Ordering::Relaxed);
                                    self.win_level[i] = (self.win_level[i] + 1).min(ARM_LEVEL_MAX);
                                }
                            }
                        }
                    }
                    let base = MARKS_BASE >> 12;
                    let words = ((rdna::kernels::MARK_SPAN_BYTES >> 12) / 64) as usize;
                    let list: Vec<u64> = if told { w } else { (p0..p1).collect() };
                    for p in list {
                        if p >= base && p < base + 64 * words as u64 {
                            let i = (p - base) as usize;
                            l.wdirty[i / 64].fetch_or(1 << (i % 64), Ordering::AcqRel);
                            self.stats.arm_late_pages += 1;
                        }
                    }
                }
                Err(e) => {
                    self.stats.arm_fails += 1;
                    for win in w0..w1 {
                        if let Some(i) = Self::arm_index(win) {
                            l.quiet[i].store(now, Ordering::Relaxed);
                        }
                    }
                    if self.stats.arm_fails <= 8 {
                        crate::warn!("native exec: armed windows: [{a:#x}, +{n:#x}) not armed: {e}");
                    }
                }
            }
        }
        self.stats.arm_round_max = self.stats.arm_round_max.max(self.stats.arms - arms0);
    }

    /// The loads whose words GPU work wrote and guest memory does not hold yet (taken from the
    /// mirror on the GPU), and the others, None when all of them are.
    /// The gathers the guest thread has done since the last look: their pages stamped as landed
    /// (`stamp_landed`) and out of the pending union (`mirror_split`, `loads_clean`).
    fn settle_gathers(&mut self) {
        let done = GUEST_V_DONE.load(Ordering::Acquire);
        // (`landed_exact`: the range write-backs' pages and the pages the gathers' records wrote
        // stamped once the guest thread passed their value, instead of the written ranges' pages.)
        while self.ranges_pending.front().is_some_and(|&(v, _)| v <= done) {
            if let Some((_, p)) = self.ranges_pending.pop_front() {
                self.stamp_landed(&p);
            }
        }
        if GATHER_LANDED_FIRST.load(Ordering::Acquire) <= done {
            let now: Vec<(u64, Vec<u64>)> = {
                let mut g = GATHER_LANDED.lock();
                let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut *g).into_iter().partition(|e| e.0 <= done);
                GATHER_LANDED_FIRST.store(later.iter().map(|e| e.0).min().unwrap_or(u64::MAX), Ordering::Release);
                *g = later;
                now
            };
            for (_, pages) in &now {
                self.stamp_landed_pages(pages);
            }
        }
        if self.gather_pending.front().is_some_and(|&(v, _)| v <= done) {
            let exact = landed_exact();
            let lost = LANDED_LOST.load(Ordering::Acquire);
            while self.gather_pending.front().is_some_and(|&(v, _)| v <= done) {
                if let Some((v, p)) = self.gather_pending.pop_front() {
                    // (A gather whose landed list ran over: its written ranges' pages, as before.)
                    if !exact || v <= lost {
                        self.stamp_landed(&p);
                    }
                }
            }
            let mut u = Pages::default();
            for (_, p) in &self.gather_pending {
                for (&a, &b) in &p.0 {
                    u.add(a, b);
                }
            }
            self.pending_union = u;
        }
    }

    /// Whether a record's load words need nothing at its command (`loads_foot`): none outside the
    /// marks window, none on a page GPU work wrote that guest memory does not hold yet (the sets
    /// `mirror_split` reads) and none on a page a write-back landed on after `h` (the clocks
    /// `loads_changed` reads). Its loads' pages gathered into up to `LOAD_RANGES` ranges in one
    /// pass, each range checked once; false where they need more (checked load by load then).
    /// ~4,800 records a flip at the level load need more than three, none with a load outside
    /// the window (`DS_NATIVE_LOADS_WHY`); sixteen ranges for them saved ~0.1 ms of the
    /// executor's ~3.2 a flip of these checks, the rate the same (NATIVE-TRIED.md 2026-12-04).
    fn loads_clean(&mut self, loads: &[(u32, u64, u32)], h: u64) -> bool {
        let why = self.loads_clean_why(loads, h);
        if loads_why_on() {
            LOAD_CLEAN_WHY[why].fetch_add(1, Ordering::Relaxed);
        }
        why == 0
    }

    /// `loads_clean`'s answer with its reason: 0 clean, 1 outside the window or past
    /// `LOAD_RANGES` ranges, 2 GPU writes not yet landed on their pages, 3 a landing stamped
    /// after the hand-over.
    fn loads_clean_why(&mut self, loads: &[(u32, u64, u32)], h: u64) -> usize {
        let mut r = [(0u64, 0u64); LOAD_RANGES];
        let mut n = 0usize;
        for &(_, a, k) in loads {
            if k == 0 {
                continue;
            }
            let a = a & !3;
            let len = 4 * k as u64;
            if !in_window(a, len) {
                return 1;
            }
            let (p0, p1) = (a >> 12, ((a + len - 1) >> 12) + 1);
            match r[..n].iter_mut().find(|x| p0 <= x.1 && x.0 <= p1) {
                Some(x) => *x = (x.0.min(p0), x.1.max(p1)),
                None if n < LOAD_RANGES => {
                    r[n] = (p0, p1);
                    n += 1;
                }
                None => return 1,
            }
        }
        self.settle_gathers();
        let spans = [self.dirty_gather.span(), self.pending_union.span(), self.dma_dirty.span()];
        let base = MARKS_BASE >> 12;
        for &(p0, p1) in &r[..n] {
            let near = |k: usize| spans[k].is_some_and(|(lo, hi)| p0 < hi && lo < p1);
            if (near(0) && self.dirty_gather.overlaps(p0, p1)) || (near(1) && self.pending_union.overlaps(p0, p1)) || (near(2) && self.dma_dirty.overlaps(p0, p1)) {
                return 2;
            }
            if !self.landed_at.is_empty() && p0 >= base {
                for blk in (p0 - base) >> LANDED_SHIFT..=(p1 - 1 - base) >> LANDED_SHIFT {
                    if self.landed_at.get(blk as usize).is_some_and(|&c| c > h) {
                        if self.landed_pg.is_empty() {
                            return 3;
                        }
                        let (lo, hi) = ((blk << LANDED_SHIFT).max(p0 - base), ((blk + 1) << LANDED_SHIFT).min(p1 - base));
                        if (lo..hi).any(|i| landed_after(&self.landed_at, &self.landed_pg, i as usize, h)) {
                            return 3;
                        }
                    }
                }
            }
        }
        0
    }

    fn mirror_split(&mut self, tsharps: &[(u32, u64, u8)], loads: &[(u32, u64, u32)]) -> (Vec<(u32, u64, u32)>, Option<Vec<(u32, u64, u32)>>) {
        // (GPU work's results not yet in guest memory: written since the last gather, or by a gather
        // the guest thread has not done yet. Every page written since the last drain counted, ~40 ms
        // a heavy gameplay flip went to copying nearly every record's words from the mirror, run
        // -220615 against -220140.)
        self.settle_gathers();
        // (Each set's span first: most loads lie outside them all, and three interval lookups a
        // load were ~5% of the executor's thread in heavy views, run -020852.)
        let spans = [self.dirty_gather.span(), self.pending_union.span(), self.dma_dirty.span()];
        // (The last few answers by page range: a record's loads mostly lie in one to three pages, and
        // the sets' lookups were ~3.5% of the executor's thread in heavy views, run -045316.)
        let mut memo = [(u64::MAX, 0u64, false); 4];
        let mut mi = 0usize;
        let mut dirty = |s: &Self, a: u64, n: u32| {
            if !in_window(a, 4 * n as u64) {
                return false;
            }
            let (p0, p1) = (a >> 12, ((a + 4 * n.max(1) as u64 - 1) >> 12) + 1);
            if let Some(e) = memo.iter().find(|e| e.0 == p0 && e.1 == p1) {
                return e.2;
            }
            let near = |k: usize| spans[k].is_some_and(|(lo, hi)| p0 < hi && lo < p1);
            let r = (near(0) && s.dirty_gather.overlaps(p0, p1)) || (near(1) && s.pending_union.overlaps(p0, p1)) || (near(2) && s.dma_dirty.overlaps(p0, p1));
            memo[mi & 3] = (p0, p1, r);
            mi += 1;
            r
        };
        if !mirror_loads() || !loads.iter().any(|&(_, a, n)| n > 0 && dirty(self, a & !3, n)) {
            return (Vec::new(), None);
        }
        // (The T#s' addresses as the walk read them, `Disp::images`: read again here they were ~3% of
        // the executor's thread in heavy views, run -011019.)
        let (mut gpu, mut cpu) = (Vec::new(), Vec::new());
        for &(at, a, n) in loads {
            let a = a & !3;
            if n == 0 || !dirty(self, a, n) {
                cpu.push((at, a, n));
                continue;
            }
            let is_t = |k: u32| {
                let x = a + 4 * k as u64;
                tsharps.iter().any(|&(_, t, _)| t <= x && x < t + 32)
            };
            let mut k = 0u32;
            while k < n {
                let (k0, t) = (k, is_t(k));
                while k < n && is_t(k) == t {
                    k += 1;
                }
                let piece = (at + k0, a + 4 * k0 as u64, k - k0);
                if t {
                    cpu.push(piece);
                } else {
                    self.stats.mirror_words += piece.2 as u64;
                    gpu.push(piece);
                }
            }
        }
        (gpu, Some(cpu))
    }

    /// `DS_NATIVE_ALONE_TAKE_CHECK`: the pages `check` (page, copied before, marked by the look,
    /// marked at the take) read back from the mirror after all the work so far and compared with
    /// guest memory now.
    fn take_check_now(&mut self, check: &[(u64, bool, bool, bool)]) {
        self.stats.take_checks += 1;
        let mut i = 0;
        while i < check.len() {
            // (A run of consecutive pages read back at once.)
            let mut j = i + 1;
            while j < check.len() && check[j].0 == check[j - 1].0 + 1 {
                j += 1;
            }
            let (p0, n) = (check[i].0, (j - i) as u64);
            let mut mine = vec![0u8; (n * PAGE) as usize];
            if self.ex.read(p0 << 12, &mut mine).is_err() {
                i = j;
                continue;
            }
            for (k, &(p, known, looked, at_take)) in check[i..j].iter().enumerate() {
                self.stats.check_pages += 1;
                let a = p << 12;
                let mut guest = vec![0u8; PAGE as usize];
                unsafe { std::ptr::copy_nonoverlapping(a as *const u8, guest.as_mut_ptr(), PAGE as usize) };
                let m = &mine[k * PAGE as usize..(k + 1) * PAGE as usize];
                let differ = m.iter().zip(&guest).filter(|(x, y)| x != y).count();
                if differ == 0 {
                    continue;
                }
                self.stats.check_differ += 1;
                let mut d = Vec::new();
                let now = super::ww::peek(p, p + 1, &mut d) && !d.is_empty();
                if at_take {
                    self.stats.check_at_take += 1;
                } else if now {
                    self.stats.check_after += 1;
                } else {
                    self.stats.check_unmarked += 1;
                }
                if self.stats.check_differ <= 80 {
                    let first = m.iter().zip(&guest).position(|(x, y)| x != y).unwrap_or(0);
                    let imported = self.imports.as_ref().is_some_and(|im| im.covering(a, PAGE).is_some());
                    crate::info!("native exec: take check: page {a:#x} differs in {differ} bytes (first at +{first:#x}: mirror {:02x?}, guest {:02x?}); copied before {known}, marked by the look {looked}, marked at the take {at_take}, marked now {now}, imported {imported}, owner {} (window armed by us {}); take {}, executor flip {}", &m[first..(first + 8).min(PAGE as usize)], &guest[first..(first + 8).min(PAGE as usize)], crate::engine::names().get(&crate::engine::owner(a)).cloned().unwrap_or_else(|| format!("{}", crate::engine::owner(a))), self.win_is_armed(a >> 12 >> look_shift()), self.stats.takes, self.flips);
                }
            }
            i = j;
        }
    }

    /// Pages `p0..p1` that need the guest thread drained before they are read from guest memory:
    /// GPU work wrote them since the last drain (`gpu_dirty`, a fill or copy of the GPU's included).
    /// (Drains only where their GPU results were not yet in guest memory, and only as long as their
    /// gathers took, cost ~2% of the rate and left the level's first frame as long, 2026-12-04,
    /// NATIVE-TRIED.md.)
    /// Whether pages [p0, p1) hold GPU results not yet in guest memory, the gathers settled
    /// before (`settle_gathers`): written since the last gather (`dirty_gather`), by a gather the
    /// guest thread has not made yet (`pending_union`), or by a fill or copy of the command
    /// processor's (`dma_dirty`, written back by range). A page the GPU wrote whose gathers the
    /// guest thread made holds its results in guest memory: its take reads them there. Most long
    /// drains were for one such page, each 75-105 ms of waiting for all the GPU's work and the
    /// guest thread's effects (runs -053555, -054033).
    fn needs_drain(&self, p0: u64, p1: u64) -> bool {
        self.gpu_dirty.overlaps(p0, p1) && (!exact_drains() || self.dirty_gather.overlaps(p0, p1) || self.pending_union.overlaps(p0, p1) || self.dma_dirty.overlaps(p0, p1))
    }

    /// `drain_guest`'s cause, for its log: of `ranges` (pages; the first 65,536 counted) those
    /// GPU-written since the last drain, of them those with GPU results not yet in guest memory
    /// (written since the last gather or by a gather not done), those DMA-written.
    fn drain_cause(&mut self, site: u64, ranges: &[(u64, u64)]) {
        self.settle_gathers();
        let (mut n, mut gd, mut pend, mut dma, mut first) = (0u64, 0u64, 0u64, 0u64, None);
        'all: for &(p0, p1) in ranges {
            for p in p0..p1 {
                if n >= 65536 {
                    break 'all;
                }
                n += 1;
                let pending = self.dirty_gather.overlaps(p, p + 1) || self.pending_union.overlaps(p, p + 1);
                if pending || self.gpu_dirty.overlaps(p, p + 1) {
                    gd += 1;
                    first.get_or_insert(p);
                    if pending {
                        pend += 1;
                    }
                }
                if self.dma_dirty.overlaps(p, p + 1) {
                    dma += 1;
                }
            }
        }
        let owner = first.map_or(255, |p| crate::engine::owner(p << 12) as u64);
        self.drain_note = Some([site, n, gd, pend, dma, owner]);
    }

    /// `native syncups` (diagnosis): a gather point forced, the work so far submitted, and the
    /// guest thread's effects up to it made (2 s at most), so guest memory holds the GPU's results.
    fn drain_guest(&mut self) {
        let t = Instant::now();
        let empty = GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: None, lod: None };
        let _ = self.guest_point(empty, None, true);
        let _ = self.ex.flush();
        let want = LAST_SENT_V.load(Ordering::Acquire);
        let done0 = GUEST_V_DONE.load(Ordering::Acquire);
        // (When the GPU passed the last value, and the guest thread's time over effects meanwhile:
        // which of the two a long drain waits for.)
        let (dev, sem, _) = self.ex.timeline_info();
        let gpu_now = || unsafe { dev.get_semaphore_counter_value(sem) }.unwrap_or(0);
        let a0 = GUEST_APPLY_NS.load(Ordering::Relaxed);
        let mut gpu_at: Option<Duration> = None;
        let tw = Instant::now();
        while GUEST_V_DONE.load(Ordering::Acquire) < want && t.elapsed() < Duration::from_secs(2) && !crate::gpu::shutting_down() {
            if gpu_at.is_none() && gpu_now() >= want {
                gpu_at = Some(tw.elapsed());
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        // (The hitch census, NATIVE-DESIGN.md 9 step 1: the executor waiting for the guest
        // thread to apply the GPU's results.)
        let site_k = self.drain_note.as_ref().map_or(0, |n| n[0].min(3) as usize);
        crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Mirror, t, || format!("a drain for {} (the GPU's results into guest memory first)", ["?", "a take's pages", "a snapshot's spans", "an upload"][site_k]));
        // (One of 20 ms or more logged with its cause, the first 60: at the level's first frame a
        // take's drain took ~1 s, the title's reads of GPU results timing out meanwhile, run -014514.)
        if let Some(n) = self.drain_note.take() {
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if t.elapsed() >= Duration::from_millis(20) && LOGGED.fetch_add(1, Ordering::Relaxed) < 60 {
                let site = ["?", "a take's pages", "a snapshot's spans", "an upload"][n[0].min(3) as usize];
                let c = gpu_now();
                let gpu = match gpu_at {
                    Some(d) => format!("after {:.1} ms", d.as_secs_f64() * 1e3),
                    None if c >= want => "at its first look".to_string(),
                    None => format!("not yet ({} values short)", want - c),
                };
                crate::info!("native exec: alone mode: a drain of {:.1} ms at flip {} ({:.1} ms waiting for {} timeline values to be done; the GPU passed the last {gpu}, the guest thread's effects took {:.1} ms meanwhile): {site}, {} pages, {} GPU-written since the last drain ({} of them with GPU results not yet in guest memory), {} DMA-written; the first GPU-written one's allocator {}", t.elapsed().as_secs_f64() * 1e3, self.flips, tw.elapsed().as_secs_f64() * 1e3, want.saturating_sub(done0), (GUEST_APPLY_NS.load(Ordering::Relaxed) - a0) as f64 / 1e6, n[1], n[2], n[3], n[4], n[5]);
            }
        }
        if GUEST_V_DONE.load(Ordering::Acquire) < want {
            self.stats.sync_late += 1;
        }
        let (g, d) = (std::mem::take(&mut self.gpu_dirty), std::mem::take(&mut self.dma_dirty));
        self.stamp_landed(&g);
        self.stamp_landed(&d);
        self.stats.sync_drains += 1;
        self.stats.t_sync += t.elapsed();
        static REP: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
        let mut r = REP.lock();
        if r.is_none_or(|r| r.elapsed() >= Duration::from_secs(10)) {
            *r = Some(Instant::now());
            crate::info!("native exec: alone mode: uploads after the GPU's effects (`native syncups`) so far: {} drains, {:.0} ms in all, {} at the 2 s limit; {} uploads read again; {} copies needed no drain; {} drains left out, the GPU's results in guest memory already", self.stats.sync_drains, self.stats.t_sync.as_secs_f64() * 1e3, self.stats.sync_late, self.stats.sync_rereads, self.stats.sync_skipped, self.stats.drains_landed);
        }
    }

    /// The executor's account of its lost device, once: the driver's report, the mirror's device
    /// range, the checkpoints, video memory, and each faulting address against the mirror (the guest
    /// address it stands for, its page bound now or not) and the imports (live, dropped or freed).
    fn report_lost(&mut self, q: u32, e: &str) {
        if self.lost.is_some() {
            return;
        }
        self.lost = Some(self.flips);
        crate::error!("native exec: the executor's device was lost at flip {} (queue {q:#x}: {e}); the driver's report: {}; the mirror at device addresses {:#x}..{:#x} (guest {:#x}..); checkpoints: {}; video memory: the system memory's heap {}, the device's {}; its work is dropped from here on", self.flips, self.ex.gpu.fault_report(), self.ex.mirror.address, self.ex.mirror.address + self.ex.mirror.size, self.ex.mirror.base, self.ex.checkpoint_report(), host_heap(), device_budget().map_or("unknown".to_string(), |(u, b)| format!("{} of budget {} MiB", u >> 20, b >> 20)));
        let addrs: Vec<u64> = self.ex.gpu.fault_addresses().into_iter().filter(|&a| a != 0).collect();
        let m = &self.ex.mirror;
        let in_mirror: Vec<String> = addrs.iter().filter(|&&a| a >= m.address && a < m.address + m.size).map(|&a| {
            let g = m.base + (a - m.address);
            format!("{a:#x} at guest {g:#x} (its page bound now: {})", m.is_bound(g))
        }).collect();
        crate::error!("native exec: the faulting addresses in the mirror: {}", if in_mirror.is_empty() { "none".to_string() } else { in_mirror.join("; ") });
        // (Alone mode: whether a faulting address lies in an import, live, dropped or freed: the
        // losses at the title's remaps wrote past the mirror, NATIVE-FINDINGS.md.)
        if let Some(im) = self.imports.as_ref() {
            let w: Vec<String> = addrs.iter().map(|&a| im.which(a)).collect();
            crate::error!("native exec: the faulting addresses against the imports: {}", if w.is_empty() { "none reported".to_string() } else { w.join("; ") });
        }
        // (What the driver had bound at each faulting address and what it unbound there lately,
        // as it reported them: `native::addrbook`.)
        if self.ex.gpu.book_on() {
            let w: Vec<String> = addrs.iter().map(|&a| ::native::addrbook::which(a)).collect();
            crate::error!("native exec: the faulting addresses against the device's address bindings ({}): {}", ::native::addrbook::census(), if w.is_empty() { "none reported".to_string() } else { w.join("; ") });
        }
    }

    fn run_op(&mut self, q: u32, o: Op) {
        doing(OP_KINDS[op_kind(&o)]);
        self.op_n += 1;
        // (Lost where main's code saw it first, an upload's submit: the account all the same.)
        if self.lost.is_none() && crate::gpu::exec::DEVICE_LOST.load(Ordering::Relaxed) {
            self.report_lost(q, "lost as main's code saw it");
        }
        self.ex.gq = q;
        // (`DS_NATIVE_LANES=1`: the title's compute queues' ops recorded for the compute-family queue,
        // the graphics ring's for the graphics queue, NATIVE-DESIGN.md 7m; serial for now.)
        if lanes_on() {
            if let Err(e) = self.ex.set_lane(lane_of(q)) {
                crate::warn!("native exec: lanes: {e}");
            }
        }
        let t0 = Tick::now();
        // (`DS_NATIVE_EXEC_WATCH`: what this op is, when it can write memory.)
        let watched = watch_at().and_then(|_| match &o {
            Op::Dispatch(d) => Some(format!("dispatch {:016x}", d.prog.hash)),
            Op::Draw(d) => Some(format!("draw vs {:016x} ps {:016x}", d.vs.0.hash, d.ps.as_ref().map_or(0, |p| p.0.hash))),
            Op::Upload(v) => Some(format!("an upload of {} ranges", v.len())),
            Op::Write { addr, .. } => Some(format!("a CP write at {addr:#x}")),
            Op::Fill { addr, bytes, .. } => Some(format!("a fill {addr:#x}+{bytes:#x}")),
            Op::Copy { src, dst, bytes } => Some(format!("a copy {src:#x} to {dst:#x}+{bytes:#x}")),
            Op::ImageFill { base, len, .. } => Some(format!("an image fill {base:#x}+{len:#x}")),
            Op::FastClear(_) => Some("a fast clear".to_string()),
            _ => None,
        });
        let kind = match &o {
            Op::Upload(_) => 0,
            Op::Dispatch(_) => 1,
            _ => 2,
        };
        let ok = op_kind(&o);
        let mut o = o;
        if continuous() && snaps_on() && snaps_every() {
            let ts = Tick::now();
            let mark = matches!(o, Op::SnapMark(_));
            self.snap_apply(q, &mut o);
            let e = ts.elapsed();
            self.stats.t_snap_apply += e;
            if mark {
                self.stats.t_snap_marks += e;
            }
        }
        // (A streak of a program's small dispatches ends at any other op but takes, `streak`.)
        if !matches!(o, Op::Take(..) | Op::Dispatch(_)) {
            self.streak.1 = 0;
        }
        let tk = Tick::now();
        let before = (self.stats.pipes + self.stats.gfx_pipes, self.img.stats.now_fills + self.img.stats.refills, self.ex.stats.binds, self.ex.stats.wait_ns, self.stats.t_frame_wait);
        // (An upload or a take: its ranges and bytes, and the counts it moves, for the log of a
        // long one, `up_counts`: 186 ms of uploads in one hitch frame, one take of 116 ms, run
        // -055551, with no wait for the GPU in it.)
        let up_desc = match &o {
            Op::Take(r, _) => Some(("a take", r.len() as u64, r.iter().map(|&(a, b)| b.saturating_sub(a)).sum::<u64>() * PAGE)),
            Op::Upload(v) => Some(("an upload", v.len() as u64, v.iter().map(|i| i.1.len() as u64).sum::<u64>())),
            _ => None,
        };
        let up0 = up_desc.map(|_| self.up_counts());
        let is_draw = matches!(o, Op::Draw(_));
        let r = match o {
            Op::Take(ranges, at) => self.take_op(ranges, at),
            Op::Upload(mut v) => {
                // (Lanes: these pages written into the mirror on this lane now, `win_copy`.)
                if self.ex.lanes_active() {
                    let (l, nv) = (self.ex.cur_lane() as u8, self.ex.lane_next_value(self.ex.cur_lane()));
                    for (a, b) in &v {
                        for w in (a >> 16)..=((a + (b.len() as u64).max(1) - 1) >> 16) {
                            self.win_copy.insert(w, (l, nv));
                        }
                    }
                }
                // (`native coherent` with imports: what imported guest memory holds is copied by the
                // GPU in its order, after a gather where GPU work wrote its pages since the last one;
                // no drain, no read of it here. The rest as before, its windows asked for.)
                let mut gpu_r = Ok(());
                if alone() && COHERENT.load(Ordering::Relaxed) && self.imports.is_some() {
                    let mut copies: Vec<(ash::vk::Buffer, u64, u64, u64)> = Vec::new();
                    let mut rest: Vec<(u64, Vec<u8>)> = Vec::new();
                    {
                        let im = self.imports.as_ref().unwrap();
                        for (a, b) in v.drain(..) {
                            let dma = self.dma_dirty.overlaps(a >> 12, (a + b.len() as u64 + PAGE - 1) >> 12);
                            match im.covering(a, b.len() as u64).filter(|_| !dma) {
                                Some((buf, off)) => copies.push((buf, off, a, b.len() as u64)),
                                None => {
                                    super::imports::ask(a);
                                    rest.push((a, b));
                                }
                            }
                        }
                    }
                    v = rest;
                    if !copies.is_empty() {
                        if copies.iter().any(|&(_, _, a, n)| self.dirty_gather.overlaps(a >> 12, (a + n + PAGE - 1) >> 12)) {
                            let empty = GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: None, lod: None };
                            let _ = self.guest_point(empty, None, true);
                            self.stats.import_gathers += 1;
                        }
                        let bytes: u64 = copies.iter().map(|c| c.3).sum();
                        self.copies_after_gathers(&copies);
                        gpu_r = self.ex.copy_imports(&copies);
                        QUEUED_BYTES.fetch_sub(bytes.min(QUEUED_BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
                    }
                }
                if !v.is_empty() && alone() && SYNC_UPS.load(Ordering::Relaxed) {
                    let old = v.iter().any(|(a, b)| self.gpu_dirty.overlaps(*a >> 12, (*a + b.len() as u64 + PAGE - 1) >> 12));
                    if old {
                        self.settle_gathers();
                    }
                    if old && !v.iter().any(|(a, b)| self.needs_drain(*a >> 12, (*a + b.len() as u64 + PAGE - 1) >> 12)) {
                        self.stats.drains_landed += 1;
                    }
                    if v.iter().any(|(a, b)| self.needs_drain(*a >> 12, (*a + b.len() as u64 + PAGE - 1) >> 12)) {
                        let r: Vec<(u64, u64)> = v.iter().map(|(a, b)| (*a >> 12, (*a + b.len() as u64 + PAGE - 1) >> 12)).collect();
                        self.drain_cause(3, &r);
                        self.drain_guest();
                    } else {
                        self.stats.sync_skipped += 1;
                    }
                    for (a, b) in v.iter_mut() {
                        if readable(*a, b.len() as u64) {
                            unsafe { std::ptr::copy_nonoverlapping(*a as *const u8, b.as_mut_ptr(), b.len()) };
                        }
                    }
                    self.stats.sync_rereads += 1;
                }
                if v.is_empty() {
                    gpu_r
                } else {
                    let bytes: u64 = v.iter().map(|i| i.1.len() as u64).sum();
                    let items: Vec<(u64, &[u8])> = v.iter().map(|(a, b)| (*a, &b[..])).collect();
                    let r = self.ex.upload_many(&items);
                    QUEUED_BYTES.fetch_sub(bytes.min(QUEUED_BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
                    gpu_r.and(r)
                }
            }
            Op::Dispatch(d) => {
                self.seq += 1;
                self.cur_queue = q;
                if let Some(n) = d.note.as_ref() {
                    let w: Vec<String> = n.iter().map(|(b, s)| format!("{b:#x}+{s:#x}")).collect();
                    self.order.push((self.seq, q, format!("{:08x} writes {}", d.prog.hash >> 32, w.join(","))));
                }
                if exact_wb() && d.prog.plan.resources.iter().any(|r| r.written) {
                    self.gather_due = true;
                }
                let m0 = ITEM_RUNS_X[1].load(Ordering::Relaxed);
                let r = if d.gpu.is_empty() {
                    self.dispatch(*d)
                } else {
                    let mut d = d;
                    let gpu = std::mem::take(&mut d.gpu);
                    let chk = self.gpu_loads_capture(&gpu);
                    let r = self.dispatch(*d);
                    self.gpu_loads_probe(chk);
                    r
                };
                member_cost(if ITEM_RUNS_X[1].load(Ordering::Relaxed) != m0 { 4 } else { 5 }, t0);
                r
            }
            Op::Write { addr, data, wd } => {
                self.ex.gsync(0, addr);
                let lw = label_watch();
                if lw != 0 && addr <= lw && lw < addr + 4 * data.len() as u64 && label_line() {
                    crate::info!("native exec: label {lw:#x} at flip {}: a CP write by queue {q:#x}: {:x?}", self.flips, &data[((lw - addr) / 4) as usize..((lw - addr) / 4 + 2).min(data.len() as u64) as usize]);
                }
                // (RELEASE_MEM and WRITE_DATA write after the work before them: as buffer markers,
                // `label_markers`, or after a full barrier.)
                let lm = label_markers();
                let mark = lm >= 1 && self.ex.markers_ok() && (!wd || (lm >= 2 && data.len() <= 4 && self.ex.full_pending()));
                if !mark {
                    self.ex.order_why(0);
                }
                let due = self.ex.submitted() + 1;
                for (k, v) in data.iter().enumerate() {
                    self.labels.insert(addr + 4 * k as u64, *v);
                    self.fresh.insert(addr + 4 * k as u64);
                    if alone() {
                        self.label_due.insert(addr + 4 * k as u64, due);
                    }
                    if wb_turn_on() && super::shadow::reset_seen(addr + 4 * k as u64) {
                        flag_write_note(addr + 4 * k as u64, self.flips, q, *v, due);
                    }
                }
                // (`load_filter`: the CP write's page joins the gathered set, stamped as it lands.)
                if load_filter() && alone() && SYNC_UPS.load(Ordering::Relaxed) && !data.is_empty() {
                    self.dirty_gather.add(addr >> 12, (addr + 4 * data.len() as u64 + PAGE - 1) >> 12);
                    if self.ex.lanes_active() {
                        self.dirty_by_lane[self.ex.cur_lane()].add(addr >> 12, (addr + 4 * data.len() as u64 + PAGE - 1) >> 12);
                    }
                }
                // (Lanes: the label's release by this lane and its next value, `label_rel`.)
                if self.ex.lanes_active() && !data.is_empty() {
                    let (l, v) = (self.ex.cur_lane(), self.ex.lane_next_value(self.ex.cur_lane()));
                    for k in 0..data.len() as u64 {
                        self.label_rel.insert(addr + 4 * k, (l as u8, v));
                    }
                }
                // (Its labels are the GPU's until they reach guest memory at a later guest point: a
                // take's copy of their page puts them back, `pending_labels`.)
                if label_overlay() && alone() && !data.is_empty() {
                    if self.pending_labels.len() > 4096 {
                        let done = GUEST_V_DONE.load(Ordering::Acquire);
                        self.pending_labels.retain(|_, e| e.0 > done);
                    }
                    for (k, v) in data.iter().enumerate() {
                        self.pending_labels.insert(addr + 4 * k as u64, (due, *v));
                    }
                }
                if in_span(addr, 4 * data.len() as u64) {
                    if mark {
                        self.ex.write_marker(addr, &data)
                    } else {
                        self.ex.write(addr, &data)
                    }
                } else {
                    Ok(())
                }
            }
            Op::Fill { addr, bytes, value } => {
                self.ex.order_why(1);
                if alone() && SYNC_UPS.load(Ordering::Relaxed) && bytes > 0 {
                    self.gpu_dirty.add(addr >> 12, (addr + bytes + PAGE - 1) >> 12);
                    self.dma_dirty.add(addr >> 12, (addr + bytes + PAGE - 1) >> 12);
                }
                self.ex.fill(addr, bytes, value)
            }
            Op::Copy { src, dst, bytes } => {
                self.ex.order_why(2);
                if alone() && alone_wb_on() {
                    self.wb_pending.push((dst, bytes));
                }
                if alone() && SYNC_UPS.load(Ordering::Relaxed) && bytes > 0 {
                    self.gpu_dirty.add(dst >> 12, (dst + bytes + PAGE - 1) >> 12);
                    self.dma_dirty.add(dst >> 12, (dst + bytes + PAGE - 1) >> 12);
                }
                self.ex.copy(src, dst, bytes)
            }
            // (A passed wait: what follows comes after its producer's work.)
            Op::Wait { addr, wide, func, reference, mask, walk, .. } => {
                self.ex.gsync(1, addr);
                // (Lanes: a label the other lane released last: this lane's work from here after
                // that release, NATIVE-DESIGN.md 7m step d.)
                if self.ex.lanes_active() {
                    if let Some(&(l, v)) = self.label_rel.get(&addr) {
                        if l as usize != self.ex.cur_lane() {
                            if let Err(e) = self.ex.lane_wait(l as usize, v) {
                                crate::warn!("native exec: lanes: a wait across them: {e}");
                            }
                        }
                    }
                }
                // (Alone mode: what passed a wait on a label the executor's own writes set.)
                if alone() && self.label_due.contains_key(&addr) {
                    let ok = |v: u64| compare(func, v & mask, reference & mask);
                    let own = self.wait_value(addr, wide).filter(|_| self.is_fresh(addr, wide));
                    let done = GUEST_V_DONE.load(Ordering::Acquire);
                    let delivered = self.label_due.get(&addr).is_some_and(|&d| done >= d);
                    let (walk_ok, guest_ok) = (walk.is_some_and(ok), guest_value(addr, wide).is_some_and(ok));
                    let own_ok = own.is_some_and(ok) && !delivered;
                    let why = if own_ok || guest_ok {
                        None
                    } else if walk_ok {
                        self.stats.waits_walk_only += 1;
                        Some("the walk's value")
                    } else {
                        self.stats.waits_held_only += 1;
                        Some("its own value held past 100 ms")
                    };
                    if let Some(why) = why {
                        static N: AtomicU64 = AtomicU64::new(0);
                        if N.fetch_add(1, Ordering::Relaxed) < 40 {
                            crate::info!("native exec: alone mode: queue {q:#x}'s wait on {addr:#x} at flip {} passed on {why} only (reference {reference:#x}, function {func}; the walk's {walk:x?}, own {own:x?} delivered {delivered}, guest memory's {:x?}; blocked {:.1} ms)", self.flips, guest_value(addr, wide), self.blocked.get(&q).map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3));
                        }
                    }
                }
                if order_watch().is_some() {
                    let ok = |v: u64| compare(func, v & mask, reference & mask);
                    let done = GUEST_V_DONE.load(Ordering::Acquire);
                    let due = self.label_due.get(&addr).copied();
                    let w = format!("{addr:#x} (function {func}, reference {reference:#x}): the walk's {walk:x?} {}, own {:x?} fresh {} due {due:?} done {done}, guest memory's {:x?} {}", walk.is_some_and(ok), self.wait_value(addr, wide), self.is_fresh(addr, wide), guest_value(addr, wide), guest_value(addr, wide).is_some_and(ok));
                    self.stats.last_wait_why.insert(q, w);
                }
                if addr == label_watch() && label_line() {
                    crate::info!("native exec: label {addr:#x} at flip {}: queue {q:#x} passes its wait (function {func}, reference {reference:#x}, mask {mask:#x}): the walk's value {walk:x?}, the executor's own {:x?} (fresh {}), guest memory's {:x?}", self.flips, self.wait_value(addr, wide), self.is_fresh(addr, wide), guest_value(addr, wide));
                }
                self.ex.order_why(3);
                // (The takes' floor raised only for a wait the CPU may have released after the walk:
                // one met by its label's value at the walk, or by the executor's own write of it,
                // brings no CPU writes the commands after it could read beyond those before their
                // walk, which their stamps cover (`LOOK_CLOCK`). Every wait raised it before: ~9,400
                // looks a heavy flip, a dozen waits in a row on one queue at times, run -003633.)
                let ok = |v: u64| compare(func, v & mask, reference & mask);
                let quiet = alone() && (walk.is_some_and(ok) || (self.wait_value(addr, wide).is_some_and(ok) && self.is_fresh(addr, wide)));
                if quiet {
                    self.stats.waits_quiet += 1;
                } else {
                    self.stats.waits_floor += 1;
                    self.look_floor = LOOK_CLOCK.fetch_add(1, Ordering::SeqCst) + 1;
                }
                if super::shadow::TIMELINE_ON.load(Ordering::Relaxed) {
                    crate::info!("native exec: timeline: queue {q:#x} passed its wait at {addr:#x} (function {func}, reference {reference:#x}, mask {mask:#x}; the walk's value {walk:x?}, the executor's own {:x?} fresh {}, guest memory's {:x?})", self.wait_value(addr, wide), self.is_fresh(addr, wide), guest_value(addr, wide));
                }
                Ok(())
            }
            Op::Barrier => {
                self.ex.order_why(4);
                Ok(())
            }
            Op::Draw(d) => {
                self.seq += 1;
                if exact_wb() && (d.vs.0.plan.resources.iter().any(|r| r.written) || d.ps.as_ref().is_some_and(|p| p.0.plan.resources.iter().any(|r| r.written))) {
                    self.gather_due = true;
                }
                if d.plan.depth.as_ref().is_some_and(|(s, _)| trace_depth() != 0 && s.key.base == trace_depth()) {
                    self.order.push((self.seq, q, "draw".to_string()));
                }
                if d.gpu.is_empty() {
                    self.draw(d)
                } else {
                    let mut d = d;
                    let gpu = std::mem::take(&mut d.gpu);
                    let chk = self.gpu_loads_capture(&gpu);
                    let r = self.draw(d);
                    self.gpu_loads_probe(chk);
                    r
                }
            }
            Op::FastClear(c) => {
                self.cur_queue = q;
                self.fast_clear(*c)
            }
            Op::ImageFill { base, len, value, writer, color } => {
                self.cur_queue = q;
                match color {
                    Some(c) => self.image_fill_color(base, len, c, writer),
                    None => self.image_fill(base, len, value, writer),
                }
            }
            // (Held frames: made an Upload at the release. Every frame drawn: applied before the
            // match, `snap_apply`.)
            Op::SnapMark(_) => Ok(()),
            Op::MirrorRelease(gs) => {
                // (Pages whose GPU results guest memory does not hold yet stay bound. Those given
                // back are copied in again at their next take: their copied bits cleared. Without
                // that, a page bound again kept fresh memory's bytes: broken geometry from the
                // second window on and 0.5 s of GPU a flip, walk -200758.)
                let per = 1u64 << (TOUCH_SHIFT - 12);
                let gs: Vec<u64> = gs
                    .into_iter()
                    .filter(|&g| {
                        let busy = self.gpu_busy(g, per);
                        if busy {
                            self.stats.mirror_kept_gpu += 1;
                        }
                        !busy
                    })
                    .collect();
                let n = self.ex.mirror_release(&gs);
                let base = MARKS_BASE >> 12;
                for &g in &gs {
                    let p0 = (SPAN_BASE >> 12) + g * per;
                    for p in p0.max(base)..p0 + per {
                        let i = (p - base) as usize;
                        if let Some(w) = self.known.get_mut(i / 64) {
                            *w &= !(1u64 << (i % 64));
                        }
                    }
                }
                self.stats.mirror_unbound += n;
                Ok(())
            }
            Op::Flip(buffer, tag) => {
                // (A flip op's parts timed: one over 50 ms logs them, `FLIP_PARTS`.)
                let tf0 = Instant::now();
                let mut tp = [Duration::ZERO; 10];
                self.stats.subs_in_frame = 0;
                self.flips += 1;
                EXEC_FLIPS.store(self.flips, Ordering::Relaxed);
                // (Each flip: the submissions the GPU finished since the last that took over 50 ms
                // of its own time, logged with what they held: an arrival's flip took 0.8 s on the
                // GPU and the boot's first movie 0.7-1 s at times, `SubWhat`.)
                self.ex.flip_now = self.flips;
                for (own, span, w) in self.ex.take_heavy() {
                    if own >= 50_000_000 && HEAVY_SAID.fetch_add(1, Ordering::Relaxed) < 300 {
                        crate::info!("native exec: a heavy submission by executor flip {}: {:.1} ms of the GPU's own ({:.1} ms from its start to its end), {w}", self.flips, own as f64 / 1e6, span as f64 / 1e6);
                    }
                }
                // (A slow flip: over 300 ms since the executor's last, its time by op kind, blocked
                // and idle, the first 60: at the level's first frames it ran over a second behind
                // and the title's reads of GPU results went on without them, 2026-12-04 early.)
                {
                    static GAP: parking_lot::Mutex<Option<(Instant, [Duration; 16], Duration, Duration, [u64; 4])>> = parking_lot::Mutex::new(None);
                    let xs = [self.ex.stats.gpu_busy_ns, self.ex.stats.wait_ns, self.ex.stats.submit_thread_ns, self.ex.stats.submit_job_wait_ns];
                    let mut g = GAP.lock();
                    if let Some((t0, k0, b0, i0, x0)) = g.as_ref() {
                        let d = tf0 - *t0;
                        if d > Duration::from_millis(300) {
                            static N: AtomicU64 = AtomicU64::new(0);
                            if N.fetch_add(1, Ordering::Relaxed) < 60 {
                                let mut v: Vec<(usize, Duration)> = (0..16).map(|i| (i, self.stats.t_kinds[i].saturating_sub(k0[i]))).collect();
                                v.sort_by(|a, b| b.1.cmp(&a.1));
                                let parts: Vec<String> = v.iter().take(5).filter(|x| x.1 > Duration::from_millis(1)).map(|(i, t)| format!("{} {:.0}", OP_KINDS[*i], t.as_secs_f64() * 1e3)).collect();
                                let ms = |k: usize| xs[k].saturating_sub(x0[k]) as f64 / 1e6;
                                let behind: Vec<String> = {
                                    let (w, dn) = (ALONE_WALKED.lock().clone(), ALONE_DONE.lock().clone());
                                    w.iter().filter_map(|(q, &n)| {
                                        let b = n.saturating_sub(dn.get(q).copied().unwrap_or(0));
                                        (b > 0).then(|| format!("{q:#x} {b}"))
                                    }).collect()
                                };
                                crate::info!("native exec: a slow flip: executor flip {} came {:.0} ms after the last: ops (ms) {}; blocked {:.0} ms, idle {:.0} ms; its GPU's command buffers {:.0} ms, its waits for its GPU {:.0} ms, the submission thread {:.0} ms on its own and {:.0} ms waiting for the recording worker; {} of the title's reads of GPU results waiting; submissions walked and not done: {}", self.flips, d.as_secs_f64() * 1e3, parts.join(", "), self.stats.blocked.saturating_sub(*b0).as_secs_f64() * 1e3, self.stats.idle.saturating_sub(*i0).as_secs_f64() * 1e3, ms(0), ms(1), ms(2), ms(3), READS_WAITING.load(Ordering::Relaxed), if behind.is_empty() { "none".to_string() } else { behind.join(", ") });
                            }
                        }
                    }
                    *g = Some((tf0, self.stats.t_kinds, self.stats.blocked, self.stats.idle, xs));
                }
                // (The hitch census's totals, `explain_frame`.)
                self.publish();
                // (An A/B phase ended by a switch change: its flips, the GPU's busy time and the
                // executor's a flip.)
                let g = SWITCH_GEN.load(Ordering::Relaxed);
                if g != self.ab_phase.0 {
                    let (_, f0, gpu0, busy0) = self.ab_phase;
                    let n = self.flips.saturating_sub(f0).max(1);
                    if f0 > 0 {
                        crate::info!("native exec: A/B phase ended at flip {}: {} flips, the GPU busy {:.2} ms a flip, the executor busy {:.2} ms a flip", self.flips, n, (self.ex.stats.gpu_busy_ns - gpu0) as f64 / 1e6 / n as f64, (self.stats.busy - busy0).as_secs_f64() * 1e3 / n as f64);
                    }
                    self.ab_phase = (g, self.flips, self.ex.stats.gpu_busy_ns, self.stats.busy);
                }
                // (The arms and the private pages timed apart: flip ops of 50-90 ms at loads and
                // arrivals had their time in neither named part, 2026-12-05.)
                let ta = Instant::now();
                self.arm_flip();
                tp[8] += ta.elapsed();
                let ta = Instant::now();
                self.private_flip();
                tp[9] += ta.elapsed();
                if self.flips % 600 == 0 && self.stats.arms > 0 {
                    let armed: u32 = looks().armed.iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum();
                    crate::info!("native exec: armed windows: {} armed now ({} MiB); so far {} looks passed over, {} windows armed ({} rounds cut short by the time budget, at most {} windows in a round), {} arms failed, {} armed windows looked at again (a CPU write or a disarm), {} disarmed (switch-offs and brakes), {} brakes, {} pages found written right after arming; {} labels put back over takes' copies", armed, (armed as u64) << (look_shift() + 12) >> 20, self.stats.looks_passed, self.stats.arms, self.stats.arm_cut, self.stats.arm_round_max, self.stats.arm_fails, self.stats.arms_lost, self.stats.disarms, self.stats.arm_brakes, self.stats.arm_late_pages, self.stats.label_overlays);
                }
                self.stats.gath_union += self.gath_flip.len();
                self.gath_flip = Pages::default();
                if self.flips % 600 == 0 && gpu_loads_check() > 0 {
                    let mut v: Vec<(u64, [u64; 3])> = self.stats.gl_by_prog.drain().filter(|(_, c)| c[1] + c[2] > 0).collect();
                    v.sort_by(|a, b| (b.1[1] + b.1[2]).cmp(&(a.1[1] + a.1[2])));
                    let s: Vec<String> = v.iter().take(16).map(|(p, c)| format!("{p:016x} {} of {} ({} later)", c[1] + c[2], c[0], c[1])).collect();
                    let x = &mut self.stats;
                    let mut w: Vec<(u64, u64)> = x.gl_words_by_prog.drain().collect();
                    w.sort_by(|a, b| b.1.cmp(&a.1));
                    let ws: Vec<String> = w.iter().take(12).map(|(p, c)| format!("{p:016x} x{c}")).collect();
                    crate::info!("native exec: GPU loads over the last 600 flips: {} commands with them, {} sampled, {} loads compared, {} the same, {} the mirror holding guest memory's later words, {} other; passed over {} on GPU-written pages, {} outside the window or unread; differing by program: {}; record words changed since the walk under them {} (by program: {})", x.gl_cmds, x.gl_sampled, x.gl_loads, x.gl_same, x.gl_newer, x.gl_other, x.gl_passed_gpu, x.gl_passed_out, s.join(", "), x.gl_words, ws.join(", "));
                    x.gl_words = 0;
                    (x.gl_cmds, x.gl_sampled, x.gl_loads, x.gl_same, x.gl_newer, x.gl_other, x.gl_passed_gpu, x.gl_passed_out) = (0, 0, 0, 0, 0, 0, 0, 0);
                }
                // (`DS_NATIVE_WB_OWNERS=1`: the gathers of one flip in 16 copied, counted by owner here.)
                if ::native::exec::wb_owners_on() {
                    let census = self.flips % 16 == 0;
                    if census {
                        self.stats.wbc_flips += 1;
                    }
                    self.ex.wbc_on = census;
                    let st = &mut self.stats;
                    self.ex.wbc_drain(&mut |window, count, pages, tag| {
                        let mut here: HashMap<u8, u64> = HashMap::new();
                        for &p in pages {
                            *here.entry(crate::engine::owner(window + 4096 * p as u64)).or_insert(0) += 1;
                        }
                        let mut top: Vec<(u8, u32)> = here.iter().map(|(&o, &c)| (o, c as u32)).collect();
                        top.sort_by(|a, b| b.1.cmp(&a.1));
                        top.truncate(3);
                        let writers = st.wbc_writers.remove(&(((tag >> 32) << 8) | (tag & 0xff))).unwrap_or_default();
                        let wtop = wbc_match(window, pages, writers);
                        if st.wbc_writers.len() > 512 {
                            st.wbc_writers.clear();
                        }
                        if st.wbc_seq.len() >= 4096 {
                            st.wbc_seq.drain(..2048);
                        }
                        st.wbc_seq.push((tag, count, pages.len() as u32, top, wtop));
                        let scale = if pages.is_empty() { 0.0 } else { count as f64 / pages.len() as f64 };
                        for (&o, &c) in &here {
                            *st.wbc_owner.entry(o).or_insert(0.0) += c as f64 * scale;
                        }
                        let top = here.iter().max_by_key(|e| *e.1).map_or(0, |e| *e.0);
                        st.wbc_sizes.push((count, top));
                    });
                    if self.flips % 640 == 0 && self.stats.wbc_flips > 0 {
                        let names = crate::engine::names();
                        let nm = |o: u8| names.get(&o).cloned().unwrap_or_else(|| format!("owner {o}"));
                        let fl = self.stats.wbc_flips as f64;
                        let mut o: Vec<(u8, f64)> = self.stats.wbc_owner.drain().collect();
                        o.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let total: f64 = o.iter().map(|e| e.1).sum();
                        let mut z = std::mem::take(&mut self.stats.wbc_sizes);
                        z.sort_by(|a, b| b.0.cmp(&a.0));
                        let big = z.iter().filter(|e| e.0 >= 4096).count() as f64 / fl;
                        let mid = z.iter().filter(|e| e.0 >= 512 && e.0 < 4096).count() as f64 / fl;
                        let small = z.iter().filter(|e| e.0 < 512).count() as f64 / fl;
                        crate::info!("native exec: the gathers' touched pages by engine allocator (DS_NATIVE_WB_OWNERS, {} census flips, 1 in 16): {:.0} pages a flip: {}; gathers a flip: {:.1} of 4,096 pages or more, {:.1} of 512-4,095, {:.1} smaller; the largest: {}", self.stats.wbc_flips, total / fl, o.iter().take(10).map(|(k, c)| format!("{} {:.0}", nm(*k), c / fl)).collect::<Vec<_>>().join(", "), big, mid, small, z.iter().take(12).map(|(c, k)| format!("{c} ({})", nm(*k))).collect::<Vec<_>>().join(", "));
                        self.stats.wbc_flips = 0;
                    }
                }
                if self.flips % 600 == 0 && late_words_on() && !self.stats.late_by_owner.is_empty() {
                    let names = crate::engine::names();
                    let mut v: Vec<(u8, [u64; 5])> = self.stats.late_by_owner.drain().collect();
                    v.sort_by(|a, b| b.1[0].cmp(&a.1[0]));
                    let s: Vec<String> = v.iter().map(|(o, c)| format!("{o} {}: {} changed, {} landed, {} the CPU's seen by a look since, {} the CPU's after the last look, {} unexplained", names.get(o).map_or("?", |s| s.as_str()), c[0], c[1], c[2], c[3], c[4])).collect();
                    crate::info!("native exec: late words over the last 600 flips (loads, by engine allocator): {}", s.join("; "));
                }
                if self.flips % 600 == 0 && self.stats.loads_kept + self.stats.loads_skipped + self.stats.loads_clean > 0 {
                    crate::info!("native exec: records' loads read again from guest memory over the last 600 flips: {:.0} a flip, {:.0} passed over (their pages not copied since their submission's hand-over); records whose loads needed nothing, their pages checked by range, {:.0} a flip; chunks of copy clocks {}", self.stats.loads_kept as f64 / 600.0, self.stats.loads_skipped as f64 / 600.0, self.stats.loads_clean as f64 / 600.0, self.copied_at.iter().filter(|c| c.is_some()).count());
                    crate::info!("native exec: pages stamped as landed over the last 600 flips: {:.0} a flip from the gathers (their records and landed lists; {} pages listed so far), {:.0} by range ({}); since the last drain GPU work wrote {} pages, fills and copies {} (spanning {} pages); so far {} drains ({:.0} ms)", self.stats.landed_pages[0] as f64 / 600.0, WB_LANDED_LISTED.load(Ordering::Relaxed), self.stats.landed_pages[1] as f64 / 600.0, if landed_exact() { "what landed, DS_NATIVE_LANDED_EXACT" } else { "the written ranges' pages, DS_NATIVE_LANDED_EXACT=0" }, self.gpu_dirty.len(), self.dma_dirty.len(), self.dma_dirty.span().map_or(0, |(a, b)| b - a), self.stats.sync_drains, self.stats.t_sync.as_secs_f64() * 1e3);
                    self.stats.landed_pages = [0; 2];
                    self.stats.loads_clean = 0;
                    self.stats.loads_kept = 0;
                    self.stats.loads_skipped = 0;
                    if loads_why_on() {
                        let w: Vec<u64> = LOAD_CLEAN_WHY.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
                        crate::info!("native exec: records' loads checked by range over the last 600 flips (DS_NATIVE_LOADS_WHY): {} clean, {} outside the window or past the ranges, {} on GPU writes not yet landed, {} on landings stamped after their hand-over", w[0], w[1], w[2], w[3]);
                    }
                }
                if self.flips % 600 == 0 && self.stats.gath_sum > 0 {
                    crate::info!("native exec: the gathers' pages a flip over the last 600 flips: {:.0} in all, {:.0} distinct", self.stats.gath_sum as f64 / 600.0, self.stats.gath_union as f64 / 600.0);
                    self.stats.gath_sum = 0;
                    self.stats.gath_union = 0;
                }
                // (Why batches of writing draws were not joined, every 600 flips: `gfx::JOIN_WHY`.)
                if self.flips % 600 == 0 {
                    let w: Vec<u64> = ::native::exec::JOIN_WHY.iter().map(|x| x.load(Ordering::Relaxed)).collect();
                    let ex = ::native::exec::JOIN_EXAMPLE.lock().map(|g| g.clone()).unwrap_or_default();
                    crate::info!("native exec: batches of writing draws not joined so far: the join off {}, the batch's writers not joinable {} ({}), the draw not joinable {} ({}), it reads what they write {} ({}), it writes what they read {} ({})", w[0], w[1], ex[1], w[2], ex[2], w[3], ex[3], w[4], ex[4]);
                }
                // (`DS_NATIVE_EXEC_GPU_PROFILE=<executor flip>`: that flip's work timed command by
                // command on the GPU.)
                if GPROF_REQ.swap(false, Ordering::Relaxed) {
                    GPROF_AT.store(self.flips + 2, Ordering::Relaxed);
                }
                let gp = gpu_profile_flip();
                if gp != 0 && self.flips + 1 == gp {
                    if let Err(e) = self.ex.gprof_begin() {
                        crate::warn!("native exec: the GPU profile not begun: {e}");
                    }
                } else if gp != 0 && self.flips + 1 > gp && self.flips + 1 < gp + gprof_flips() {
                    self.ex.gsync(2, self.flips + 1);
                } else if gp != 0 && self.flips + 1 == gp + gprof_flips() {
                    self.gpu_profile_report();
                }
                // (Every frame drawn: at most `FRAMES_IN_FLIGHT` frames of its work queued on its
                // GPU. Without a bound, its thread ran ahead of its GPU, which shares the GPU with
                // main's renderer: each picture done later than the one before, the window up to
                // 15 flips behind main's, and 1 flip in 3 with a picture for want of free slots.)
                if continuous() {
                    let _ = self.ex.flush();
                    self.frame_values.push_back(self.ex.submitted());
                    while self.frame_values.len() > FRAMES_IN_FLIGHT {
                        let v = self.frame_values.pop_front().unwrap();
                        let t = Instant::now();
                        let _ = self.ex.wait_value(v);
                        self.stats.t_frame_wait += t.elapsed();
                        tp[0] += t.elapsed();
                    }
                }
                // (Every frame drawn: the pipelines made saved to the cache's file 120 flips after the
                // last, on a thread: without holds it was saved only at the startup's syncs, and
                // every run made the menu's pipelines again, ~120 ms each at their first frame.)
                // (And every 30 s while pipelines are being made: the gate's load made new ones for
                // minutes, never 120 flips apart, and a run the memory guard ended lost them all.)
                static PCACHE_SAVED: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
                let due = continuous() && (self.flips >= self.stats.last_pipe_flip + 120 || PCACHE_SAVED.lock().is_none_or(|t| t.elapsed() >= Duration::from_secs(30)));
                let tc = Instant::now();
                let saved = due && self.ex.gpu.save_pipeline_cache_async();
                tp[7] += tc.elapsed();
                if saved {
                    *PCACHE_SAVED.lock() = Some(Instant::now());
                    crate::info!("native exec: the pipeline cache saved at flip {} (on a thread)", self.flips);
                }
                // (Every frame drawn: the predictions' checks, and its time by kind every 600 flips.)
                if continuous() {
                    self.poll_probes();
                    // (The textures' last uses in flips. Counted by time too (60 a second), under
                    // memory pressure at the load's ~1-3 flips a second every texture looked unused
                    // between two frames: ~20 GiB given back and filled again, run -173719.)
                    self.img.now = self.flips;
                    self.grave_flush();
                    // (The title's flip this one is, the numbering the comparison and the traces'
                    // `_FROM` switches use: the executor's own count runs ~1,500 behind it.)
                    // (Alone mode, no comparison: the flips carry no tag, the executor's own count.)
                    self.img.title_flip = if tag == 0 && alone() { self.flips } else { tag };
                    if WATCH_FROM_REQ.swap(false, Ordering::Relaxed) {
                        let at = if alone() { self.flips + 1 } else { tag + 1 };
                        super::images::WATCH_FROM.store(at, Ordering::Relaxed);
                        crate::info!("native exec: traces and the NaN watch from flip {at} (`native watchfrom`)");
                    }
                    // (`DS_NATIVE_EXEC_DEPTH_WATCH=<hex base>`, diagnosis: from the title's flip
                    // `DS_NATIVE_EXEC_DEPTH_WATCH_FROM` on, the executor's depth image at that base read
                    // back after each flip's work: the share of its texels at 0 and at 1 and their
                    // mean, a line a flip in depth-watch.csv.)
                    // (`DS_NATIVE_EXEC_NAN_WATCH=<hex base>+...`, diagnosis: from the title's flip
                    // `DS_NATIVE_EXEC_DEPTH_WATCH_FROM` on, the NaN halves of the executor's
                    // RGBA16F images at those bases (all layers) after each flip's work, a line a flip
                    // in nan-watch.csv; a rise of more than 2000 over the lowest of the last 30 flips
                    // asks for a drift check, `NAN_ONSET`.)
                    // (Alone mode: from the executor's flip, its flips carrying no tag.)
                    let wat = if alone() { self.flips } else { tag };
                    if !nan_watch().is_empty() && wat >= nan_watch_from() && (wat % nan_watch_every() == 0 || wat < NAN_DENSE_TO.load(Ordering::Relaxed)) {
                        let mut counts: Vec<u64> = Vec::new();
                        // (Per image: NaN, infinite and huge (4096 or more) halves, and the box of
                        // texels holding any of them, x, y and z or layer: where the garbage is.)
                        let mut details: Vec<String> = Vec::new();
                        let mut partial_total = 0u64;
                        for &b in nan_watch() {
                            let key = self.img.images.keys().find(|k| k.base == b && k.format == ash::vk::Format::R16G16B16A16_SFLOAT).copied();
                            let mut nan = u64::MAX;
                            let mut detail = "-".to_string();
                            if let Some(k) = key {
                                let depth = if k.ty3d { k.layers.max(1) as u64 } else { k.layers.max(1) as u64 };
                                let len = k.width as u64 * k.height as u64 * depth * 8;
                                if let Ok(b) = self.ex.read_level(&self.img.images[&k].n, 0, 0, if k.ty3d { 1 } else { k.layers.max(1) }, len) {
                                    let (mut n, mut inf, mut huge) = (0u64, 0u64, 0u64);
                                    // (Texels NaN in some of their channels but not all: the native's own,
                                    // main's NaN in these volumes being all four channels, run -031509; red
                                    // alone there, green alone in run -033246.)
                                    let mut r_only = 0u64;
                                    for t in b.chunks_exact(8) {
                                        let k = (0..4).filter(|&c| {
                                            let h = u16::from_le_bytes([t[2 * c], t[2 * c + 1]]);
                                            h & 0x7C00 == 0x7C00 && h & 0x03FF != 0
                                        }).count();
                                        // (`DS_NATIVE_EXEC_NAN_WATCH_NEG=1`: a finite negative colour channel
                                        // counts too: the fog's in-scattering went negative before the
                                        // picture went dark, run -122933.)
                                        let neg = nan_watch_neg() && (0..3).any(|c| {
                                            let h = u16::from_le_bytes([t[2 * c], t[2 * c + 1]]);
                                            h & 0x8000 != 0 && h & 0x7C00 != 0x7C00 && h & 0x7FFF >= 0x1400
                                        });
                                        if (1..4).contains(&k) || neg {
                                            r_only += 1;
                                        }
                                    }
                                    let (w, h) = (k.width as u64, k.height as u64);
                                    let mut bx = [u64::MAX, u64::MAX, u64::MAX, 0, 0, 0];
                                    for (i, c) in b.chunks_exact(2).enumerate() {
                                        let v = u16::from_le_bytes([c[0], c[1]]);
                                        let e = (v >> 10) & 0x1F;
                                        let bad = if e == 0x1F {
                                            if v & 0x03FF != 0 { n += 1 } else { inf += 1 }
                                            true
                                        } else if e >= nan_watch_hot() && (nan_watch_hot() >= 27 || i % 4 != 3) {
                                            huge += 1;
                                            true
                                        } else {
                                            false
                                        };
                                        if bad {
                                            let t = i as u64 / 4;
                                            let (x, y, z) = (t % w, (t / w) % h, t / (w * h));
                                            bx = [bx[0].min(x), bx[1].min(y), bx[2].min(z), bx[3].max(x), bx[4].max(y), bx[5].max(z)];
                                        }
                                    }
                                    partial_total += r_only;
                                    nan = if nan_watch_r_only() { r_only } else { n + inf + huge };
                                    detail = if n + inf + huge == 0 { format!("{n}/{inf}/{huge} partial {r_only}") } else { format!("{n}/{inf}/{huge} partial {r_only} x{}-{} y{}-{} z{}-{}", bx[0], bx[3], bx[1], bx[4], bx[2], bx[5]) };
                                }
                            }
                            counts.push(nan);
                            details.push(detail);
                        }
                        let total: u64 = counts.iter().filter(|&&c| c != u64::MAX).sum();
                        // (Texels NaN in some channels but not all, the game's markers being all
                        // four: computed NaN. At their first sight the next frame's images are
                        // dumped, `native dumpframe`: the inputs of the pass that made them.)
                        static PARTIAL_DUMPED: AtomicBool = AtomicBool::new(false);
                        if partial_total > 0 && !PARTIAL_DUMPED.swap(true, Ordering::Relaxed) {
                            FRAME_DUMP_REQ.store(true, Ordering::Relaxed);
                            // (`DS_NATIVE_EXEC_TRACE_AT_NAN=1`: the traced programs from the next flip.)
                            super::images::TRACE_ONSET.store(self.flips + 1, Ordering::Relaxed);
                            crate::info!("native exec: NaN watch: {partial_total} texels NaN in some channels at flip {}: the next frame's images dumped ({})", if alone() { self.flips } else { tag }, details.join("; "));
                        }
                        let cleared = NAN_CLEARS.load(Ordering::Relaxed);
                        if nan_watch_hot() < 27 && total > 0 && !nan_watch_clear().is_empty() && (cleared == 0 || (cleared < 5 && wat >= NAN_DENSE_TO.load(Ordering::Relaxed))) {
                            NAN_CLEARS.store(cleared + 1, Ordering::Relaxed);
                            NAN_DENSE_TO.store(wat + 13, Ordering::Relaxed);
                            request_clear_images(nan_watch_clear().to_vec());
                            if cleared == 0 {
                                super::images::TRACE_ONSET.store(self.flips + 1, Ordering::Relaxed);
                            }
                            crate::info!("native exec: NaN watch: hot texels at flip {wat} (title flip {}): {:x?} cleared (clear {} of 5 at most), the watch at every flip for 12 flips ({})", self.img.title_flip, nan_watch_clear(), cleared + 1, details.join("; "));
                        } else if nan_watch_hot() < 27 && total > 0 && nan_watch_clear().is_empty() && !HOT_SEEN.swap(true, Ordering::Relaxed) {
                            FRAME_DUMP_REQ.store(true, Ordering::Relaxed);
                            super::images::TRACE_ONSET.store(self.flips + 1, Ordering::Relaxed);
                            crate::info!("native exec: NaN watch: the first hot texels at flip {} (title flip {}): the next frame's images dumped, the traces from the next flip ({})", if alone() { self.flips } else { tag }, self.img.title_flip, details.join("; "));
                        }
                        self.stats.nan_hist.push_back(total);
                        while self.stats.nan_hist.len() > 30 {
                            self.stats.nan_hist.pop_front();
                        }
                        let low = self.stats.nan_hist.iter().copied().min().unwrap_or(total);
                        if total > low + if nan_watch_r_only() { 200 } else { 2000 } && !NAN_ONSET_SENT.swap(true, Ordering::Relaxed) {
                            NAN_ONSET.store(tag, Ordering::Relaxed);
                            crate::info!("native exec: NaN watch: {total} NaN, infinite or huge halves at flip {tag}, {} over the lowest of the last 30 flips: a drift check asked for ({})", total - low, details.join("; "));
                        }
                        if let Some(dir) = crate::run_dir() {
                            use std::io::Write;
                            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("nan-watch.csv")) {
                                let at = if alone() { self.flips } else { tag };
                                let _ = writeln!(f, "{at},{},{}", counts.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(","), details.join(","));
                            }
                        }
                    }
                    let (wb, wf) = depth_watch();
                    if wb != 0 && tag >= wf {
                        let key = self.img.images.keys().find(|k| k.base == wb && crate::gpu::images::is_depth(k.format)).copied();
                        if let Some(k) = key {
                            let (w, h) = (k.width as u64, k.height as u64);
                            let r = self.ex.read_level(&self.img.images[&k].n, 0, 0, 1, w * h * 4);
                            if let (Ok(b), Some(dir)) = (r, crate::run_dir()) {
                                let n = (b.len() / 4).max(1);
                                let (mut z, mut o, mut sum) = (0u64, 0u64, 0f64);
                                for c in b.chunks_exact(4) {
                                    let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                                    if x == 0.0 {
                                        z += 1;
                                    } else if x == 1.0 {
                                        o += 1;
                                    }
                                    sum += x as f64;
                                }
                                use std::io::Write;
                                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("depth-watch.csv")) {
                                    let _ = writeln!(f, "{tag},{:.4},{:.4},{:.6}", z as f64 / n as f64, o as f64 / n as f64, sum / n as f64);
                                }
                            }
                        }
                    }
                    // (Textures unused for 300 flips given back every 120: every frame drawn the
                    // executor's images only grew, ~6 GiB at the gate beside main's copies, and
                    // with the user's programs open the GPU's memory ran out.)
                    let pressed = if super::tex::on() { VRAM_PRESSURE.load(Ordering::Relaxed) } else { MEM_PRESSURE.load(Ordering::Relaxed) };
                    // (While video memory has room, textures are not given back: the census
                    // walk's twelve windows filled 6,282 textures, 22.7 GB, 2.6 s on the
                    // executor's thread, 3,033 given back unused for 300 flips and filled again
                    // on the way back. Kept, 2,272 fills, 8.5 GB, 1.1 s, the windows' hitches
                    // 9.4 -> 6.1 s and video memory's peak 61 -> 70% of its budget, runs -023056
                    // and -023442. Given back again, at most 256 a round, the longest unused
                    // first, unless under pressure.)
                    let roomy = super::tex::on() && !pressed && VRAM_ROOMY.load(Ordering::Relaxed);
                    // (Under video memory's pressure no image slab made ahead, the spares freed:
                    // 256 MiB a memory type no image used.)
                    if super::tex::on() {
                        self.ex.images.set_ahead(!pressed);
                    }
                    let (every, keep) = if pressed { (15, 30) } else { (120, 300) };
                    // (`DS_NATIVE_EXEC_EVICT_KEEP=<flips>`, diagnosis: the flips an unused image is
                    // kept, under memory pressure and with room too.)
                    let keep = evict_keep().unwrap_or(keep);
                    if self.flips >= self.stats.last_evict + every && (!roomy || evict_keep().is_some()) {
                        self.stats.last_evict = self.flips;
                        let te = Instant::now();
                        let (n, b) = self.img.evict_unused(&mut self.ex, keep, if pressed { usize::MAX } else { 256 });
                        tp[1] += te.elapsed();
                        self.stats.evict_rounds += 1;
                        if n > 0 && self.img.stats.evicted <= 20_000 && (self.img.stats.evicted == n || self.stats.evict_rounds % 10 == 0) {
                            crate::info!("native exec: {n} textures unused for {keep} flips given back at flip {} ({} MiB; {} so far, {} MiB)", self.flips, b >> 20, self.img.stats.evicted, self.img.stats.evicted_bytes >> 20);
                        }
                        // (Under video memory's pressure one slab drained at a time while the slabs'
                        // holes are large, at most 64 MiB and 64 images a round: `Reg::evict_slabs`.)
                        if pressed && super::tex::on() {
                            let te = Instant::now();
                            let (sn, sb) = self.img.evict_slabs(&mut self.ex, keep, 64 << 20, 64);
                            tp[1] += te.elapsed();
                            if sn > 0 && (self.stats.evict_rounds % 10 == 0 || self.img.stats.slab_drained == sn) {
                                let st = &self.img.stats;
                                crate::info!("native exec: {sn} images given back draining a slab at flip {} ({} MiB; {} so far; slabs drained {}, given up {}; the slabs {} MiB, {} MiB of it given out)", self.flips, sb >> 20, st.slab_drained, st.slabs_draining, st.drain_gaveup, self.ex.images.slab_bytes >> 20, self.ex.images.slab_used() >> 20);
                            }
                        }
                    }
                    if image_census_on() && self.flips >= self.stats.last_image_census + 400 {
                        self.stats.last_image_census = self.flips;
                        crate::info!("native exec: the images by kind at flip {}: {}", self.flips, self.img.census_line(30));
                    }
                    // (Every frame drawn: the mirror's pages the walk has not touched for long
                    // proposed for giving back: 120 flips under memory pressure, else 1800.)
                    if mirror_trim_on() {
                        let (every_m, keep_m) = if MEM_PRESSURE.load(Ordering::Relaxed) { (30, 120) } else { (300, 1800) };
                        if self.flips >= self.stats.last_mirror_trim + every_m {
                            self.stats.last_mirror_trim = self.flips;
                            let tm = Instant::now();
                            self.mirror_trim(keep_m);
                            tp[2] += tm.elapsed();
                        }
                    }
                    EXEC_IMAGE_BYTES.store(self.ex.images.bytes, Ordering::Relaxed);
                    EXEC_SHARED_BYTES.store(self.ex.images.shared_bytes, Ordering::Relaxed);
                    EXEC_MIRROR_HELD.store(self.ex.mirror.held_bytes(), Ordering::Relaxed);
                    EXEC_MARKS_BOUND.store(self.ex.mirror.marks.as_ref().map_or(u64::MAX, |m| m.bytes), Ordering::Relaxed);
                    let (blocks, nimp, imp) = self.ex.images.census();
                    crate::gpu::vk::IMPORTED_TWICE.store(self.ex.images.imports_local, Ordering::Relaxed);
                    EXEC_IMG_CENSUS[0].store(blocks, Ordering::Relaxed);
                    EXEC_IMG_CENSUS[1].store(nimp as u64, Ordering::Relaxed);
                    EXEC_IMG_CENSUS[2].store(imp, Ordering::Relaxed);
                    EXEC_IMG_CENSUS[3].store(self.ex.images.dedicated.saturating_sub(self.ex.images.own_freed), Ordering::Relaxed);
                    let sc = self.ex.images.slab_counts;
                    let slab_used = self.ex.images.slab_used();
                    EXEC_SLAB_FREE.store(self.ex.images.slab_bytes.saturating_sub(slab_used), Ordering::Relaxed);
                    for (i, v) in [slab_used, sc[0], sc[1], sc[2], self.ex.stats.levels_clamped, self.ex.stats.past_chain, self.ex.images.ahead_now(), self.ex.images.ahead_freed].into_iter().enumerate() {
                        EXEC_SLABS[i].store(v, Ordering::Relaxed);
                    }
                    EXEC_MIRROR_BYTES.store(self.ex.mirror.pages * self.ex.mirror.page, Ordering::Relaxed);
                    if self.flips % 300 == 0 {
                        let mut by = [0u64; 256];
                        let (mb, mp) = (self.ex.mirror.base, self.ex.mirror.page);
                        for p in self.ex.mirror.bound_pages() {
                            by[crate::engine::owner(mb + p * mp) as usize] += mp;
                        }
                        for (k, b) in by.iter().enumerate() {
                            EXEC_MIRROR_OWNERS[k].store(*b, Ordering::Relaxed);
                        }
                    }
                }
                let mark = WINDOW_MARK_EXEC.lock().take();
                if let Some(n) = mark {
                    crate::info!("native exec: window \"{n}\" at executor flip {}: the executor since the last mark in the next line", self.flips);
                    self.report_time();
                    chain_report(&n);
                    if ::native::exec::wb_owners_on() {
                        gather_seq_report(&n, &mut self.stats.wbc_seq);
                    }
                    if ::native::exec::clear_reads_on() {
                        super::shadow::clear_reads_report(&n, self.flips.saturating_sub(self.stats.clear_reads_flip));
                        self.stats.clear_reads_flip = self.flips;
                    }
                    if gather_owners() {
                        let flips = self.flips.saturating_sub(self.stats.gath_owners_flip).max(1) as f64;
                        let names: HashMap<u8, String> = crate::engine::allocators().into_iter().map(|a| (a.id, a.name)).collect();
                        let mut v: Vec<(u8, u64)> = self.stats.gath_owners.drain().collect();
                        v.sort_by(|a, b| b.1.cmp(&a.1));
                        let s: Vec<String> = v.iter().take(12).map(|(o, k)| format!("{} {:.0}", names.get(o).cloned().unwrap_or_else(|| format!("owner {o}")), *k as f64 / flips)).collect();
                        crate::info!("native exec: window \"{n}\": the gathers' pages a flip by allocator over {flips:.0} flips: {}", s.join(", "));
                    }
                    self.stats.gath_owners_flip = self.flips;
                    if self.stats.flip_parts_n > 0 {
                        let k = self.stats.flip_parts_n as f64;
                        let all: Duration = self.stats.flip_parts.iter().sum();
                        let s: Vec<String> = FLIP_PART_NAMES.iter().zip(self.stats.flip_parts.iter()).map(|(n, d)| format!("{n} {:.2}", d.as_secs_f64() * 1e3 / k)).collect();
                        crate::info!("native exec: window \"{n}\": a flip op's time over {k:.0} flips: {:.2} ms ({})", all.as_secs_f64() * 1e3 / k, s.join(", "));
                        self.stats.flip_parts = [Duration::ZERO; 11];
                        self.stats.flip_parts_n = 0;
                    }
                    crate::info!("native exec: compute pipelines so far: {} made on the executor's thread, {} taken built ahead of {} started (building {:.0} ms in all wherever it ran; the dispatches waiting {:.0} ms for the ones built ahead; {} programs met again in a new shape, {} new shapes of the title's objects begun ahead with {} pipelines)", self.stats.pipes.saturating_sub(self.stats.prebuilt), self.stats.prebuilt, self.stats.prebuilds, self.stats.compile.as_secs_f64() * 1e3, self.stats.prebuild_wait.as_secs_f64() * 1e3, self.stats.shape_starts, self.stats.shape_ahead, self.stats.shape_ahead_pipes);
                    crate::info!("native exec: graphics pipelines so far: {} made at their draw on the executor's thread ({:.0} ms), {} taken built ahead of {} started (the draws waiting {:.0} ms for the ones built ahead)", self.stats.gfx_pipes.saturating_sub(self.stats.gfx_prebuilt), self.stats.gfx_inline.as_secs_f64() * 1e3, self.stats.gfx_prebuilt, self.stats.gfx_prebuilds, self.stats.gfx_prebuild_wait.as_secs_f64() * 1e3);
                    if self.stats.miss_scans > 0 {
                        crate::info!("native exec: pipelines started on the workers at a miss so far: {} for the work queued then ({} scans, {:.1} ms); dispatches and draws served by a general form while their variant was made: {} and {} (by a dynamic form {} and {}); dispatches made alone while their batched pipeline was made: {}", self.stats.miss_started, self.stats.miss_scans, self.stats.miss_time.as_secs_f64() * 1e3, self.stats.general_uses, self.stats.general_uses_gfx, self.stats.dyn_uses[0], self.stats.dyn_uses[1], self.stats.batch_later);
                    }
                    if let Some(pb) = self.prebuild.as_ref().filter(|_| self.stats.prep_started > 0) {
                        let ready = pb.done.0.lock().keys().filter(|k| pb.prep_keys.contains(k)).count();
                        crate::info!("native prep: of {} kept variants started, {} taken built at their first use, {} built and not used yet, {} not met yet or made by the executor first; {} of the background's raised to normal priority while the executor waited for them", self.stats.prep_started, pb.prep_taken, ready, pb.prep_keys.len().saturating_sub(ready), pb.raised);
                    }
                    let is = &self.img.stats;
                    crate::info!("native exec: textures the title's streaming completed chunks of so far: {} noted, {} of the executor's at their bases, {} asked of main's cache at once beyond the flips' own", is.streamed_notes, is.streamed_known, is.streamed_asks);
                    if super::tex::on() {
                        crate::info!("native exec: {}", super::tex::line());
                    }
                    if super::own() {
                        crate::info!("native exec: its own write tracking: {}", super::watch::line());
                    }
                    let (h, m, u, hm, mm, mv) = ::native::exec::trcache::stats();
                    crate::info!("native exec: translations so far: {h} read from the cache ({hm:.0} ms), {m} translated and kept ({mm:.0} ms), {u} not kept, {mv} files of the first form moved into the packs");
                    if let Some(s) = &self.ex.gpu.store {
                        for n in s.take_notes() {
                            crate::info!("native exec: {n}");
                        }
                        crate::info!("native exec: {}", s.status());
                    }
                    if let Some(l) = &self.ex.gpu.gfx_libs {
                        for n in l.take_notes() {
                            crate::info!("native exec: {n}");
                        }
                        crate::info!("native exec: {}", l.status());
                    }
                } else if continuous() && !WINDOWS.load(Ordering::Relaxed) && (self.flips % 600 == 0 || self.last_rep.as_ref().is_none_or(|r| r.at.elapsed() >= Duration::from_secs(10))) {
                    self.report_time();
                }
                // (Every frame drawn: new images main's cache did not hold yet, tried again.)
                if continuous() {
                    doing("a flip: images not yet filled");
                    let ti = Instant::now();
                    self.img.fill_pending(&mut self.ex);
                    tp[3] += ti.elapsed();
                    doing("a flip: the textures' changes");
                    let ti = Instant::now();
                    self.img.refresh_changed(&mut self.ex);
                    tp[4] += ti.elapsed();
                    doing("a flip: blocks the GPU compressed");
                    let ti = Instant::now();
                    if let Err(e) = self.img.feed_blocks(&mut self.ex) {
                        crate::warn!("native exec: blocks the GPU compressed not fed: {e}");
                    }
                    tp[5] += ti.elapsed();
                    self.img.frame_dump_tick(&mut self.ex, self.flips);
                    self.cond_log_tick();
                    self.channel_watch_tick();
                    doing("a flip: after the images");
                }
                EXEC_FLIPS_DONE.fetch_add(1, Ordering::Relaxed);
                // (Alone mode: main's reaper woken, ~4 times a second: its cache evicts and frees
                // what no native image stands on, `gpu::exec::alone_reap_tick`.)
                if alone() && main_reaper_on() && !super::own() {
                    static REAP_AT: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
                    let mut t = REAP_AT.lock();
                    if t.is_none_or(|t| t.elapsed() >= Duration::from_millis(250)) {
                        *t = Some(Instant::now());
                        crate::gpu::exec::alone_reap_tick();
                    }
                }
                if FLIPLOG_ON.load(Ordering::Relaxed) {
                    let (b, i, w) = (self.stats.busy, self.stats.idle, self.stats.snap_wait);
                    let (pb, pi, pw) = self.stats.fliplog_last;
                    let queued: usize = self.queues.values().map(|q| q.len()).sum();
                    crate::info!("native flip-log: executor flip {} done: busy {:.1} ms, idle {:.1} ms, snapshot waits {:.1} ms since the last; {queued} ops queued", self.flips, (b - pb).as_secs_f64() * 1e3, (i - pi).as_secs_f64() * 1e3, (w - pw).as_secs_f64() * 1e3);
                    self.stats.fliplog_last = (b, i, w);
                }
                // (`DS_NATIVE_PRESENT=1`: its picture of the flipped buffer to the window.)
                if super::present::on() {
                    if let Some(a) = buffer {
                        doing("a flip: the picture to the window");
                        let tq = Instant::now();
                        self.present_flip(a, tag);
                        tp[6] += tq.elapsed();
                        doing("a flip: after the picture");
                    }
                }
                let all = tf0.elapsed();
                let rest = all.saturating_sub(tp.iter().sum::<Duration>());
                for (i, d) in tp.iter().enumerate() {
                    self.stats.flip_parts[i] += *d;
                }
                self.stats.flip_parts[10] += rest;
                self.stats.flip_parts_n += 1;
                if all >= Duration::from_millis(50) && FLIP_PARTS.fetch_add(1, Ordering::Relaxed) < 200 {
                    let named: Vec<String> = FLIP_PART_NAMES.iter().zip(tp.iter()).filter(|(_, d)| **d >= Duration::from_millis(1)).map(|(n, d)| format!("{n} {:.1}", d.as_secs_f64() * 1e3)).collect();
                    crate::info!("native exec: a long flip at flip {}: {:.1} ms: {} ms; the rest {:.1} ms", self.flips, all.as_secs_f64() * 1e3, named.join(", "), rest.as_secs_f64() * 1e3);
                }
                Ok(())
            }
            Op::Views(v, smp) => {
                self.img.register(v, smp);
                Ok(())
            }
            Op::End => {
                self.stats.subs_in_frame += 1;
                if super::shadow::TIMELINE_ON.load(Ordering::Relaxed) {
                    let queued: usize = self.queues.values().map(|v| v.len()).sum();
                    crate::info!("native exec: timeline: queue {q:#x} submission recorded ({queued} ops queued, executor flip {})", self.flips);
                }
                if look_every_end() {
                    self.look_floor = LOOK_CLOCK.fetch_add(1, Ordering::SeqCst) + 1;
                }
                if alone() {
                    let n = {
                        let e = self.alone_ends.entry(q).or_insert(0);
                        *e += 1;
                        *e
                    };
                    let _ = self.guest_with(GuestOp { addr: 0, data: Vec::new(), timestamp: false, interrupt: None, flip: None, copy: None, lod: None }, Some(GuestDone::SubEnd(q, n)));
                }
                self.ex.flush()
            }
            Op::Guest(g) => self.guest(*g),
        };
        self.prev_draw = is_draw;
        let took = tk.elapsed();
        self.stats.t_kinds[ok] += took;
        let n = self.stats.t_queue_n;
        let qi = match self.stats.t_queue_ids[..n].iter().position(|&x| x == q) {
            Some(i) => Some(i),
            None if n < 8 => {
                self.stats.t_queue_ids[n] = q;
                self.stats.t_queue_n = n + 1;
                Some(n)
            }
            None => None,
        };
        if let Some(i) = qi {
            self.stats.t_queues[i] += took;
        }
        if let (Some((what, n, bytes)), Some(c0), true) = (up_desc, up0, took >= Duration::from_millis(20)) {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 120 {
                let c1 = self.up_counts();
                let d = |i: usize| c1[i].saturating_sub(c0[i]);
                let ms = |i: usize| d(i) as f64 / 1e6;
                crate::info!("native exec: a long upload op at flip {}: {what} of {n} ranges ({} MiB) took {:.1} ms: pages copied by the GPU from imports {}, from here {}, filled with zeros {}; its parts: windows due {:.1} ms, looks {:.1} ({} looks), pages listed {:.1}, copies {:.1}; drains {} ({:.1} ms); through the ring {} MiB, the imports' copies {} MiB, the uploads' {} MiB; {} ring waits ({:.1} ms waiting for the GPU)", self.flips, bytes >> 20, took.as_secs_f64() * 1e3, d(0), d(1), d(14), ms(2), ms(3), d(6), ms(4), ms(5), d(7), ms(8), d(9) >> 20, d(10) >> 20, d(11) >> 20, d(12), ms(13));
            }
        }
        // (Every frame drawn: an op that held its thread 30 ms or more, logged: a stutter's cause.)
        if continuous() && took >= Duration::from_millis(30) {
            self.stats.long_ops += 1;
            let due = self.stats.long_ops <= 40 || self.stats.last_long_log.is_none_or(|t| t.elapsed() >= Duration::from_secs(5));
            if due {
                if self.stats.long_ops > 40 {
                    self.stats.last_long_log = Some(Instant::now());
                }
                crate::info!(
                    "native exec: a long op at flip {} (queue {q:#x}): {} took {:.1} ms (in it: {} pipelines made, {} images filled, {} mirror binds, {:.1} ms waiting for its GPU, {:.1} ms of it for the frame before last)",
                    self.flips,
                    OP_KINDS[ok],
                    took.as_secs_f64() * 1e3,
                    self.stats.pipes + self.stats.gfx_pipes - before.0,
                    self.img.stats.now_fills + self.img.stats.refills - before.1,
                    self.ex.stats.binds - before.2,
                    (self.ex.stats.wait_ns - before.3) as f64 / 1e6,
                    (self.stats.t_frame_wait - before.4).as_secs_f64() * 1e3
                );
            }
        }
        match kind {
            0 => {
                self.stats.t_upload += t0.elapsed();
                self.stats.upload_ops += 1;
            }
            1 => {}
            _ => self.stats.t_other += t0.elapsed(),
        }
        if let Err(e) = r {
            self.stats.errors += 1;
            if self.stats.errors_by.len() < 64 || self.stats.errors_by.contains_key(&e.chars().take(72).collect::<String>()) {
                *self.stats.errors_by.entry(e.chars().take(72).collect()).or_insert(0) += 1;
            }
            if e.contains("DEVICE_LOST") {
                self.report_lost(q, &e);
            } else if e.contains("TIMEOUT") && self.ex.gpu.ckpt.is_some() && !std::mem::replace(&mut self.timed_out, true) {
                crate::error!("native exec: the executor's work did not end in time at flip {} (queue {q:#x}: {e}); checkpoints: {}", self.flips, self.ex.checkpoint_report());
            } else if self.stats.errors <= 8 {
                crate::error!("native exec: queue {q:#x}: {e}");
            }
        }
        if let (Some(what), Some(wa)) = (watched, watch_at()) {
            self.watch(wa, q, &what);
        }
    }

    /// A program's handle whose T# has no format the executor knows (a null descriptor then,
    /// `Reg::make_view`): where its words came from, once a program (32 programs at most).
    fn note_null_tsharps(&mut self, prog: &Prog, rec: &[u32]) {
        use rdna::translate::native::HandleKind as H;
        if self.stats.null_reported.len() >= 32 || self.stats.null_reported.contains(&prog.hash) {
            return;
        }
        // (A diagnostic: each program looked at once every 300 flips. For every draw it was a
        // registry lookup and a decode a handle, run -033612.)
        let epoch = self.flips / 300;
        if self.null_checked.get(&prog.hash) == Some(&epoch) {
            return;
        }
        self.null_checked.insert(prog.hash, epoch);
        for h in &prog.layout.handles {
            if matches!(h.kind, H::Sampler | H::Table { .. }) {
                continue;
            }
            let storage = matches!(h.kind, H::Storage { .. } | H::StorageMips { .. });
            let Some((raw, _)) = rec.get(h.at as usize).and_then(|&i| self.img.registered(i, storage)) else { continue };
            let t = crate::gpu::desc::Tsharp::decode(&raw);
            if crate::gpu::images::Images::key_of(&t).is_none() {
                self.stats.null_reported.insert(prog.hash);
                let words: Vec<String> = prog.plan.resources.get(h.resource).map(|r| r.dwords.iter().take(8).map(|d| format!("{d:?}")).collect()).unwrap_or_default();
                crate::info!("native exec: program {:016x} at flip {}: the T# of its handle at {} has no known format ({}, words {:08x?}): a null descriptor; its words from {}", prog.hash, self.flips, h.at, t.format, raw, words.join(" "));
                break;
            }
        }
    }

    /// Every frame drawn: the T#s of the work's image handles read again as memory holds them when
    /// it runs (`SnapMem::tsharp`). The title writes some after submitting: read at the walk they
    /// were zeros or garbage (formats 0, 240, 479, 504), and the gate's fog failed on them in
    /// gameplay (run -170807). A T# changed since the walk gets an index of the executor's own
    /// (`Reg::local_index`), the record that index.
    fn redo_tsharps(&mut self, w: &Writer<'_>, rec: &mut RecRef, snap: Option<usize>) {
        let pre = rec.pre.clone();
        let (src, walk): ((&[u32], u64), &[(u32, u64, u8)]) = ((&pre.user, pre.addr), &pre.srcs.images);
        // (Alone mode with the takes: the T#s read again from guest memory where the walk found
        // them, their pointer chains not walked again (those were ~4% of the executor's thread in
        // heavy views, run -033612; the title writes T#s after submitting, not the tables'
        // pointers). From 2026-11-30 (2702e872) to 2026-12-03 this path asked a snapshot's page,
        // and the takes make none: nothing was read again, every T# stayed as the walk read it,
        // and "as at the walk" counted those.)
        if snap.is_none() && exec_takes() {
            self.redo_tsharps_guest(rec, walk);
            return;
        }
        let nows: Vec<(u32, u8, Option<[u32; 8]>)> = {
            let g = SNAPS.lock();
            let mut m = SnapMem { snap: snap.and_then(|k| g.get(&k)).filter(|s| s.done) };
            let srcs = w.image_sources(&src.0, src.1, &mut m);
            srcs.into_iter().map(|(at, a, kind)| (at, kind, m.tsharp(a))).collect()
        };
        for (at, kind, now) in nows {
            self.stats.tsharp_checked += 1;
            // (A T# of no known format at the walk: how the work runs it, the first few logged.)
            let storage0 = kind == 1 || kind == 2;
            if let Some((walk, _)) = rec.words().get(at as usize).and_then(|&i| self.img.registered(i, storage0)) {
                if crate::gpu::images::Images::key_of(&crate::gpu::desc::Tsharp::decode(&walk)).is_none() {
                    self.stats.tsharp_bad_walk += 1;
                    if self.stats.tsharp_bad_walk <= 12 {
                        let wt = crate::gpu::desc::Tsharp::decode(&walk);
                        let srcs = {
                            let g = SNAPS.lock();
                            let s = snap.and_then(|k| g.get(&k));
                            let mut m = SnapMem { snap: s.filter(|s| s.done) };
                            w.image_sources(&src.0, src.1, &mut m).into_iter().find(|x| x.0 == at).map(|(_, a, _)| {
                                let p = a >> 12;
                                let state = match s {
                                    None => "no snapshot".to_string(),
                                    Some(s) => format!("a snapshot (done {}): its page {}", s.done, if s.copied.contains_key(&p) { "copied" } else if s.spans.iter().any(|&(p0, p1)| p0 <= p && p < p1) { "under it, unchanged" } else { "not under it" }),
                                };
                                let mut g8 = [0u32; 8];
                                let now_ok = ::native::record::Memory::read(&mut super::shadow::Guest, a, &mut g8);
                                format!("T# at {a:#x}, {state}; guest memory now {}", if now_ok { format!("format {} at {:#x}", crate::gpu::desc::Tsharp::decode(&g8).format, crate::gpu::desc::Tsharp::decode(&g8).base) } else { "unreadable".into() })
                            })
                        };
                        crate::info!("native exec: a T# of no known format at the walk (format {}, base {:#x}) at flip {}, handle at {at}: {}", wt.format, wt.base, self.flips, srcs.unwrap_or_else(|| "its source not in memory".into()));
                    }
                }
            }
            let Some(now) = now else {
                self.stats.tsharp_walk += 1;
                continue;
            };
            let storage = kind == 1 || kind == 2;
            for k in 0..if kind == 3 { 2 } else { 1 } {
                let i = at as usize + k;
                let Some(&idx) = rec.words().get(i) else { continue };
                let Some((walk, view)) = self.img.registered(idx, storage) else { continue };
                if ::native::record::image_identity(&walk) == ::native::record::image_identity(&now) {
                    self.stats.tsharp_same += 1;
                    continue;
                }
                self.tsharp_changed(rec, i, idx, walk, view, now);
            }
        }
    }

    /// `redo_tsharps` with the takes (alone mode): each T# read from guest memory where the walk
    /// found it. One in a page GPU work wrote that guest memory does not hold yet keeps the walk's
    /// index, as does one not readable (`tsharp_walk`); one whose image is the walk's keeps it too
    /// (`tsharp_same`); a changed one gets an index of the executor's own (`tsharp_changed`).
    fn redo_tsharps_guest(&mut self, rec: &mut RecRef, walk: &[(u32, u64, u8)]) {
        let mut guest = super::shadow::Guest;
        for &(at, a, kind) in walk {
            self.stats.tsharp_checked += 1;
            let mut now = [0u32; 8];
            if self.gpu_unlanded(a, 32) || !::native::record::Memory::read(&mut guest, a, &mut now) {
                self.stats.tsharp_walk += 1;
                continue;
            }
            let storage = kind == 1 || kind == 2;
            for k in 0..if kind == 3 { 2 } else { 1 } {
                let i = at as usize + k;
                let Some(&idx) = rec.words().get(i) else { continue };
                let Some((walk_raw, view)) = self.img.registered(idx, storage) else { continue };
                if walk_raw == now || ::native::record::image_identity(&walk_raw) == ::native::record::image_identity(&now) {
                    self.stats.tsharp_same += 1;
                    continue;
                }
                self.tsharp_changed(rec, i, idx, walk_raw, view, now);
            }
        }
    }

    /// A T# changed since the walk (`redo_tsharps`): an index of the executor's own for it
    /// (`Reg::local_index`) into the record, unless it names no image (a null T#), main's cache
    /// holds no image at its base (no T# main drew with; native textures make their own, `tex`)
    /// or the local heap is full.
    fn tsharp_changed(&mut self, rec: &mut RecRef, i: usize, idx: u32, walk: [u32; 8], view: View, now: [u32; 8]) {
        let Some(key) = crate::gpu::images::Images::key_of(&crate::gpu::desc::Tsharp::decode(&now)).filter(|k| k.base != 0 && (super::tex::on() || crate::gpu::images::with(|im| !im.keys_at(k.base).is_empty()))) else {
            self.stats.tsharp_bad += 1;
            if self.stats.tsharp_bad <= 12 {
                let (wt, nt) = (crate::gpu::desc::Tsharp::decode(&walk), crate::gpu::desc::Tsharp::decode(&now));
                crate::info!("native exec: a T# changed since the walk at flip {} (handle at {i}) to one of no image (a null T#, or none main's cache holds): format {} at {:#x} {}x{} then, format {} at {:#x} {}x{} now (index {idx} kept)", self.flips, wt.format, wt.base, wt.width, wt.height, nt.format, nt.base, nt.width, nt.height);
            }
            return;
        };
        let mut v = view;
        v.class = super::images::natural_class(key.format);
        match self.img.local_index(now, v) {
            Some(n) => {
                rec.words_mut()[i] = n;
                self.stats.tsharp_redone += 1;
                if self.stats.tsharp_redone <= 12 {
                    let wt = crate::gpu::desc::Tsharp::decode(&walk);
                    crate::info!("native exec: a T# changed since the walk at flip {} (handle at {i}): format {} at {:#x} {}x{} then, format {:?} at {:#x} {}x{} now (index {idx} -> {n})", self.flips, wt.format, wt.base, wt.width, wt.height, key.format, key.base, key.width, key.height);
                }
            }
            None => self.stats.tsharp_full += 1,
        }
    }

    /// Whether guest [a, a+n) lies in pages GPU work wrote whose results guest memory does not
    /// hold yet (`mirror_split`'s sets: written since the last gather, by a gather not done yet, or
    /// by DMA).
    fn gpu_unlanded(&self, a: u64, n: u64) -> bool {
        if !in_window(a, n) {
            return false;
        }
        let (p0, p1) = (a >> 12, ((a + n.max(1) - 1) >> 12) + 1);
        let near = |s: Option<(u64, u64)>| s.is_some_and(|(lo, hi)| p0 < hi && lo < p1);
        (near(self.dirty_gather.span()) && self.dirty_gather.overlaps(p0, p1)) || (near(self.pending_union.span()) && self.pending_union.overlaps(p0, p1)) || (near(self.dma_dirty.span()) && self.dma_dirty.overlaps(p0, p1))
    }

    /// The classes of a program's image resources as the views its record names
    /// have them (the T#s' own, `IdRegistry::image`): a table takes its first
    /// entry's.
    /// A dispatch's compute pipeline spec (`dispatch`, and the look-ahead in `take`): the program's,
    /// with its group size, RSRC2, wave size, batched mode, its images' classes, a probe asked for,
    /// and alone mode's write marks.
    /// Why a pipeline made at its use on the executor's thread was not begun ahead (the hitch
    /// census, `note_pipe_inline`): `seen`, whether the look-ahead met its program or pair of
    /// stages (`unit`) before; after `Prebuild::take`.
    fn unbegun_why(&self, seen: bool, unit: &str) -> String {
        let Some(p) = self.prebuild.as_ref() else { return "not begun ahead: no workers".to_string() };
        if let Some((queued, by)) = p.unbegun {
            return format!("queued {:.0} ms before its use by {}, not yet begun by a worker", queued.as_secs_f64() * 1e3, BEGUN_BY[by as usize % BEGUN_BY.len()]);
        }
        let prep = if super::prep::on() { "not in the preparation, " } else { "" };
        if seen {
            format!("not begun ahead: {prep}a variant the look-ahead does not start (its {unit} met before)")
        } else {
            format!("not begun ahead: {prep}its {unit} met first at its use")
        }
    }

    /// A pipeline missing at its use whose build is not done (`draw`, `dispatch`, before it is
    /// made or waited for): `miss_ahead`.
    fn miss_note(&mut self, k: PreKey) {
        if !miss_ahead_on() || !prebuild_on() || !alone() {
            return;
        }
        if self.prebuild.as_ref().is_some_and(|p| p.done.0.lock().contains_key(&k)) {
            return;
        }
        self.miss_ahead();
    }

    /// Every pipeline the queued ops will need that is not made and that no one has begun, started
    /// on the prebuild workers, so that a first visit's pipelines build side by side, not one
    /// after another on the executor's thread. The look-ahead at the take starts only the first
    /// draw of a pair of stages and the first dispatch of a program: their other variants were
    /// made at their use, 29-36 pipelines in 16-26 s on the executor's thread at a level's first
    /// load (NATIVE-FINDINGS.md 2026-12-05, the survey). Each queued op is scanned once
    /// (`miss_scanned`); a key whose op changes before its use (a T# read again) is made there.
    fn miss_ahead(&mut self) {
        let t = Instant::now();
        let mut jobs: Vec<(u64, PreKey, PreJob)> = Vec::new();
        // (Variants for the background, after the general forms: `general_on`.)
        let mut background: Vec<(PreKey, PreJob)> = Vec::new();
        let mut marks: Vec<(u32, u64)> = Vec::new();
        {
            // (Begun by a worker, or queued already.)
            let claimed: HashSet<PreKey> = self.prebuild.as_ref().map(|p| p.claimed.lock().iter().chain(&p.front).chain(&p.back).copied().collect()).unwrap_or_default();
            let mut mine: HashSet<PreKey> = HashSet::new();
            for (&q, ops) in &self.queues {
                let seqs = self.seqs.get(&q);
                let from = self.miss_scanned.get(&q).copied();
                let mut last = None;
                for (i, o) in ops.iter().enumerate() {
                    let seq = seqs.and_then(|s| s.get(i)).copied();
                    if let (Some(s), Some(f)) = (seq, from) {
                        if s <= f {
                            continue;
                        }
                    }
                    if seq.is_some() {
                        last = seq;
                    }
                    match o {
                        Op::Draw(d) => {
                            if !prebuild_gfx_on() {
                                continue;
                            }
                            let (key, vclasses, pclasses) = self.gfx_key_of(d);
                            // (Step 2: the general form at the queued work's pace, the variant in the
                            // background, `general_on`.)
                            if let Some((gkey, gv, gp)) = self.gfx_general_of(d, &vclasses, &pclasses) {
                                let gk = PreKey::Gfx(gkey);
                                if !self.gfx.contains_key(&gkey) && !claimed.contains(&gk) && mine.insert(gk) {
                                    let (vspec, pspec) = self.gfx_specs(d, &gv, &gp);
                                    jobs.push((seq.unwrap_or(u64::MAX), gk, PreJob::Gfx(Box::new(GfxJob { vs: d.vs.0, vspec, ps: d.ps.as_ref().map(|x| x.0).zip(pspec), desc: d.plan.desc }))));
                                }
                                let k = PreKey::Gfx(key);
                                if !self.gfx.contains_key(&key) && !claimed.contains(&k) && mine.insert(k) {
                                    let (vspec, pspec) = self.gfx_specs(d, &vclasses, &pclasses);
                                    background.push((k, PreJob::Gfx(Box::new(GfxJob { vs: d.vs.0, vspec, ps: d.ps.as_ref().map(|x| x.0).zip(pspec), desc: d.plan.desc }))));
                                }
                                continue;
                            }
                            let k = PreKey::Gfx(key);
                            if self.gfx.contains_key(&key) || claimed.contains(&k) || !mine.insert(k) {
                                continue;
                            }
                            let (vspec, pspec) = self.gfx_specs(d, &vclasses, &pclasses);
                            jobs.push((seq.unwrap_or(u64::MAX), k, PreJob::Gfx(Box::new(GfxJob { vs: d.vs.0, vspec, ps: d.ps.as_ref().map(|x| x.0).zip(pspec), desc: d.plan.desc }))));
                        }
                        Op::Dispatch(d) => {
                            let mut classes = self.image_classes(&d.prog.layout, d.rec.words());
                            variant_entries(d.prog, d.w, d.rec.words(), &d.rec.srcs().formats, d.rec.srcs().lod_counted, &mut classes);
                            let pkey = (d.prog.id, d.wave64, d.local, d.rsrc2, class_key(&classes));
                            let small = matches!(d.groups, Groups::Direct(g) if g[1] == 1 && g[2] == 1 && g[0] >= 1 && g[0] <= ::native::exec::RUN_SMALL) && d.cond.is_none() && runs_for(d.prog.hash);
                            let batched = small && runs_on() && self.batchable.contains(&pkey);
                            let key = (pkey.0, pkey.1, pkey.2, pkey.3, pkey.4, batched);
                            // (Step 2: the general form at the queued work's pace, its variant in the
                            // background, `general_on`.)
                            let gclasses = general_of(d.prog, &classes);
                            if general_on() && gclasses != classes {
                                let gkey = (pkey.0, pkey.1, pkey.2, pkey.3, class_key(&gclasses), batched);
                                let gk = PreKey::Cs(gkey);
                                if !self.pipes.contains_key(&gkey) && !claimed.contains(&gk) && mine.insert(gk) {
                                    let gspec = self.pipe_spec(d, &gclasses, batched);
                                    jobs.push((seq.unwrap_or(u64::MAX), gk, PreJob::Cs(d.prog, gspec)));
                                }
                                let k = PreKey::Cs(key);
                                if !self.pipes.contains_key(&key) && !claimed.contains(&k) && mine.insert(k) {
                                    let spec = self.pipe_spec(d, &classes, batched);
                                    background.push((k, PreJob::Cs(d.prog, spec)));
                                }
                                continue;
                            }
                            let k = PreKey::Cs(key);
                            if self.pipes.contains_key(&key) || claimed.contains(&k) || !mine.insert(k) {
                                continue;
                            }
                            let spec = self.pipe_spec(d, &classes, batched);
                            jobs.push((seq.unwrap_or(u64::MAX), k, PreJob::Cs(d.prog, spec)));
                        }
                        _ => {}
                    }
                }
                if let Some(l) = last {
                    marks.push((q, l));
                }
            }
        }
        for (q, l) in marks {
            self.miss_scanned.insert(q, l);
        }
        self.stats.miss_scans += 1;
        if !jobs.is_empty() || !background.is_empty() {
            // (The nearest first: the workers take their jobs in the order sent.)
            jobs.sort_by_key(|j| j.0);
            if self.prebuild.is_none() {
                self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
            }
            if let Some(pb) = self.prebuild.as_mut() {
                for (_, k, job) in jobs {
                    if pb.begin(k, 1) {
                        let _ = pb.tx.send((k, job));
                        self.stats.miss_started += 1;
                    }
                }
                for (k, job) in background {
                    if pb.begin(k, 3) {
                        let _ = pb.tx_prep.send((k, job));
                    }
                }
            }
        }
        self.stats.miss_time += t.elapsed();
    }

    fn pipe_spec(&self, d: &Disp, classes: &[(usize, rdna::translate::NumClass)], batched: bool) -> rdna::translate::Spec {
        let mut spec = cs_spec(d.prog, d.wave64, d.local, d.rsrc2, classes, batched, self.ex.gpu.partitioned);
        // (`DS_NATIVE_EXEC_PROBE=<hash>:<pc>:<register>[:s]`: that program's stores carry the
        // register's value after the instruction at pc, an SGPR with `:s`: the translator's
        // probe, integer targets taking its raw bits. No preparation then, `start_prep`.)
        if let Some((h, pc, reg)) = probe_spec() {
            if h == d.prog.hash {
                spec.probe = Some((pc, reg));
            }
        }
        spec
    }

    /// The pipeline variants kept from earlier runs started on the prebuild workers below the
    /// look-ahead's work (`prep`, NATIVE-DESIGN.md 8.1), at the executor's start.
    /// The title's compute objects made in a shape new for their code (`CS_NEW`): where a program
    /// was dispatched from that code before, its pipelines in the new shape begun on the workers
    /// in each form its dispatches took, as the look-ahead begins them at a new shape's first
    /// dispatch (the general form first, the variant behind it), only earlier.
    fn start_new_shapes(&mut self) {
        CS_NEW_ANY.store(false, Ordering::Release);
        let new = std::mem::take(&mut *CS_NEW.lock());
        let part = self.ex.gpu.partitioned;
        for (addr, local, rsrc2, flip) in new {
            let Some((prog, forms)) = self.code_progs.get(&addr).map(|(p, f)| (*p, f.clone())) else { continue };
            if self.prebuild.is_none() {
                self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
            }
            let Some(pb) = self.prebuild.as_mut() else { return };
            let mut begun = 0u64;
            for (wave64, classes) in forms {
                if pb.seen_shapes.contains(&cs_shape(prog.id, wave64, local, rsrc2)) {
                    continue;
                }
                let key = (prog.id, wave64, local, rsrc2, class_key(&classes), false);
                let gclasses = general_of(prog, &classes);
                if general_on() && gclasses != classes {
                    let gkey = (prog.id, wave64, local, rsrc2, class_key(&gclasses), false);
                    if !self.pipes.contains_key(&gkey) && pb.begin(PreKey::Cs(gkey), 0) {
                        let _ = pb.tx.send((PreKey::Cs(gkey), PreJob::Cs(prog, cs_spec(prog, wave64, local, rsrc2, &gclasses, false, part))));
                        begun += 1;
                    }
                    if !self.pipes.contains_key(&key) && pb.begin(PreKey::Cs(key), 3) {
                        let _ = pb.tx_prep.send((PreKey::Cs(key), PreJob::Cs(prog, cs_spec(prog, wave64, local, rsrc2, &classes, false, part))));
                        begun += 1;
                    }
                } else if !self.pipes.contains_key(&key) && pb.begin(PreKey::Cs(key), 0) {
                    let _ = pb.tx.send((PreKey::Cs(key), PreJob::Cs(prog, cs_spec(prog, wave64, local, rsrc2, &classes, false, part))));
                    begun += 1;
                }
            }
            if begun > 0 {
                self.stats.shape_ahead += 1;
                self.stats.shape_ahead_pipes += begun;
                self.stats.prebuilds += begun;
                if self.stats.shape_ahead <= 40 {
                    crate::info!("native exec: the title made an object of program {:016x}'s code {addr:#x} in a new shape at title flip {flip} (the executor at flip {}): group {local:?}, RSRC2 {rsrc2:#x}: {begun} pipelines begun on the workers", prog.hash, self.flips);
                }
            }
        }
    }

    fn start_prep(&mut self) {
        let vars = super::prep::variants();
        if vars.is_empty() {
            return;
        }
        if self.prebuild.is_none() {
            self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
        }
        let part = self.ex.gpu.partitioned;
        let Some(pb) = self.prebuild.as_mut() else { return };
        let (mut nc, mut ng) = (0u64, 0u64);
        for v in vars {
            let key = match &v {
                super::prep::Variant::Cs { prog, wave64, local, rsrc2, classes, batched } => {
                    nc += 1;
                    PreKey::Cs((*prog, *wave64, *local, *rsrc2, class_key(classes), *batched))
                }
                super::prep::Variant::Gfx { vs, ps, vclasses, pclasses, desc, ps_state, vs_wave64, base_instance } => {
                    ng += 1;
                    PreKey::Gfx(gfx_key_hash(&(class_key(vclasses), class_key(pclasses), *vs, *ps, *desc, ps_state.clone(), *vs_wave64, *base_instance)))
                }
            };
            if pb.inflight.insert(key) {
                pb.prep_keys.insert(key);
                pb.began.insert(key, (Instant::now(), 2));
                let _ = pb.tx_prep.send((key, PreJob::Prep(Box::new(v), part)));
            }
        }
        self.stats.prep_started = nc + ng;
        crate::info!("native prep: {nc} compute and {ng} graphics pipelines kept from earlier runs started on the workers");
    }

    /// A draw's graphics pipeline key's hash and its stages' image classes, as `draw` makes them
    /// (the look-ahead's, `take`).
    fn gfx_key_of(&self, d: &DrawOp) -> (u64, Vec<(usize, rdna::translate::NumClass)>, Vec<(usize, rdna::translate::NumClass)>) {
        let (vclasses, pclasses) = self.stage_classes(d);
        let p = &d.plan;
        let parts = (class_key(&vclasses), class_key(&pclasses), d.vs.0.id, d.ps.as_ref().map(|x| x.0.id), p.desc, p.ps.clone(), p.vs_wave64, p.base_instance);
        (gfx_key_hash(&parts), vclasses, pclasses)
    }

    /// A draw's general form (`general_on`): its key and its stages' classes without their
    /// variants' entries, when they hold any.
    #[allow(clippy::type_complexity)]
    fn gfx_general_of(&self, d: &DrawOp, vclasses: &[(usize, rdna::translate::NumClass)], pclasses: &[(usize, rdna::translate::NumClass)]) -> Option<(u64, Vec<(usize, rdna::translate::NumClass)>, Vec<(usize, rdna::translate::NumClass)>)> {
        if !general_on() {
            return None;
        }
        let (gv, gp) = (general_of(d.vs.0, vclasses), d.ps.as_ref().map_or_else(|| general_classes(pclasses), |x| general_of(x.0, pclasses)));
        if gv == vclasses && gp == pclasses {
            return None;
        }
        let p = &d.plan;
        let parts = (class_key(&gv), class_key(&gp), d.vs.0.id, d.ps.as_ref().map(|x| x.0.id), p.desc, p.ps.clone(), p.vs_wave64, p.base_instance);
        Some((gfx_key_hash(&parts), gv, gp))
    }

    /// A draw's stages' specs for its graphics pipeline (`draw`; the look-ahead's, `take`).
    fn gfx_specs(&self, d: &DrawOp, vclasses: &[(usize, rdna::translate::NumClass)], pclasses: &[(usize, rdna::translate::NumClass)]) -> (rdna::translate::Spec, Option<rdna::translate::Spec>) {
        let p = &d.plan;
        gfx_specs_of(d.vs.0, d.ps.as_ref().map(|x| x.0), vclasses, pclasses, &p.ps, p.vs_wave64, p.base_instance, self.ex.gpu.partitioned)
    }

    /// A draw's stages' image classes as its pipeline's key and specs take them, each with its
    /// variant's entries (`variant_entries`).
    #[allow(clippy::type_complexity)]
    fn stage_classes(&self, d: &DrawOp) -> (Vec<(usize, rdna::translate::NumClass)>, Vec<(usize, rdna::translate::NumClass)>) {
        let mut vclasses = self.image_classes(&d.vs.0.layout, d.vs.2.words());
        variant_entries(d.vs.0, d.vs.1, d.vs.2.words(), &d.vs.2.srcs().formats, d.vs.2.srcs().lod_counted, &mut vclasses);
        let pclasses = d.ps.as_ref().map(|x| {
            let mut c = self.image_classes(&x.0.layout, x.2.words());
            variant_entries(x.0, x.1, x.2.words(), &x.2.srcs().formats, x.2.srcs().lod_counted, &mut c);
            c
        });
        (vclasses, pclasses.unwrap_or_default())
    }

    /// The records gathered (`grave`) sent to the grave's thread (made at the first), which drops
    /// them there; where it cannot be made, here.
    fn grave_flush(&mut self) {
        if self.grave.is_empty() {
            return;
        }
        let batch = std::mem::replace(&mut self.grave, Vec::with_capacity(GRAVE_BATCH));
        if self.grave_tx.is_none() {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<std::sync::Arc<super::shadow::PreRec>>>();
            let made = std::thread::Builder::new().name("native-grave".into()).spawn(move || {
                crate::thread::pin_native();
                while let Ok(b) = rx.recv() {
                    drop(b);
                }
            });
            if made.is_err() {
                return;
            }
            self.grave_tx = Some(tx);
        }
        if let Some(tx) = &self.grave_tx {
            let _ = tx.send(batch);
        }
    }


    fn image_classes(&self, layout: &rdna::translate::native::Layout, rec: &[u32]) -> Vec<(usize, rdna::translate::NumClass)> {
        use rdna::translate::native::HandleKind as H;
        layout
            .handles
            .iter()
            .filter_map(|h| {
                let idx = |k: usize| rec.get(h.at as usize + k).copied().unwrap_or(0);
                let c = match h.kind {
                    H::Sampled { .. } | H::Sampled3dOr2d { .. } => self.img.view_class(idx(0), false),
                    H::Storage { .. } | H::StorageMips { .. } => self.img.view_class(idx(0), true),
                    H::Table { .. } => (0..::native::record::TABLE_LEN as usize).find_map(|k| self.img.view_class(idx(k), false)),
                    H::Sampler => None,
                }?;
                Some((h.resource, c))
            })
            .collect()
    }

    /// The watched address's three dwords in the executor's memory after an
    /// op that can write memory: a change logged with the op, beside guest
    /// memory now (`DS_NATIVE_EXEC_WATCH`).
    fn watch(&mut self, wa: u64, q: u32, what: &str) {
        let from = *WATCH_FROM.get_or_init(|| std::env::var("DS_NATIVE_EXEC_WATCH_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
        if self.watch_lines >= 400 || crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) < from || !self.ex.mirror.contains(wa & !3, 12) {
            return;
        }
        let mut b = [0u8; 12];
        if self.ex.read(wa & !3, &mut b).is_err() || self.watch_last == Some(b) {
            return;
        }
        self.watch_lines += 1;
        self.watch_last = Some(b);
        let w: Vec<String> = b.chunks_exact(4).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
        let guest = if readable(wa & !3, 12) {
            let v = unsafe { std::slice::from_raw_parts((wa & !3) as *const u32, 3) };
            format!("{:08x} {:08x} {:08x}", v[0], v[1], v[2])
        } else {
            "unreadable".to_string()
        };
        crate::info!("native exec: watch {wa:#x}: [{}] after {what} on queue {q:#x} at flip {} (guest memory now [{guest}])", w.join(" "), self.flips);
    }

    /// A fast clear (`Front::fast_clears`): the executor's image of the
    /// surface cleared as main clears it at its next use, to the value the
    /// fill stored, else to what the metadata's first words hold in the
    /// mirror now (one code throughout): HTILE 0 clears depth and stencil
    /// to the surface's clear values and all ones leaves it; a DCC code
    /// gives a colour (main's `dcc_clear_color`). A layered depth surface's
    /// runs of layers are cleared alone, each by its own first block.
    fn fast_clear(&mut self, c: FastClearOp) -> Result<(), String> {
        let k = self.img.resolved(&c.key);
        if !self.img.images.contains_key(&k) {
            self.stats.fc_no_image += 1;
            return Ok(());
        }
        let mut runs: Vec<(u64, u32, u32)> = Vec::new();
        match (c.layers, crate::gpu::images::meta_layer_bytes(&c.key)) {
            (0, _) | (_, None) => runs.push((c.meta, 0, ash::vk::REMAINING_ARRAY_LAYERS)),
            (mask, Some(per)) => {
                let top = c.key.layers.min(128);
                let mut j = 0u32;
                while j < top {
                    if mask >> j & 1 == 0 {
                        j += 1;
                        continue;
                    }
                    let s = j;
                    while j < top && mask >> j & 1 == 1 {
                        j += 1;
                    }
                    runs.push((c.meta + s as u64 * per, s, j - s));
                }
            }
        }
        for (meta, first, count) in runs {
            let v = match c.known {
                Some(v) => v,
                None => {
                    if !in_span(meta, 64) {
                        self.stats.fc_unread += 1;
                        continue;
                    }
                    let dk = (meta, c.writer);
                    let got = match (predict(), self.clear_decisions.get(&dk).copied()) {
                        (true, Some(w)) => {
                            self.stats.clear_predicted += 1;
                            self.check_later(ProbeWhat::Clear(dk, w), &[(meta, 64)]);
                            w
                        }
                        _ => {
                            let mut buf = [0u8; 64];
                            if self.ex.read(meta, &mut buf).is_err() {
                                self.stats.fc_unread += 1;
                                continue;
                            }
                            let words: Vec<u32> = buf.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                            let w = crate::gpu::images::uniform_word(&words);
                            if predict() {
                                self.clear_decisions.insert(dk, w);
                            }
                            w
                        }
                    };
                    match got {
                        Some(v) => v,
                        None => {
                            self.stats.fc_mixed += 1;
                            continue;
                        }
                    }
                }
            };
            let img = &self.img.images[&k].n;
            // (Over main's memory: main's own clear writes it.)
            if img.shared {
                continue;
            }
            if crate::gpu::images::is_depth(k.format) {
                if v == u32::MAX {
                    continue;
                }
                if v != 0 {
                    self.stats.fc_other += 1;
                    continue;
                }
                self.ex.clear_image(img, Some((f32::from_bits(c.clear[0]), c.clear[1] & 0xFF)), None, first, count)?;
                if trace_fills() {
                    self.order.push((self.seq, self.cur_queue, format!("a fast clear of {:#x} {:?}: depth {} stencil {:#x}", k.base, k.format, f32::from_bits(c.clear[0]), c.clear[1] & 0xFF)));
                }
            } else {
                match crate::gpu::exec::dcc_clear_color(v & 0xFF, k.format, c.clear) {
                    Ok(Some(color)) => self.ex.clear_image(img, None, Some(color), first, count)?,
                    Ok(None) => continue,
                    Err(_) => {
                        self.stats.fc_other += 1;
                        continue;
                    }
                }
            }
            self.stats.fc_applied += 1;
        }
        Ok(())
    }

    /// A write or fill over [base, base + len) (`Front::image_fills`): each
    /// of the executor's images whose guest bytes it covers (main's
    /// `zero_filled` rule: from the image's base through its span, not a much
    /// larger range) is cleared when what was stored is zero (a fill's value,
    /// else the mirror's words at its start, middle and end now). The title
    /// zero-fills the volumetric fog's density volume with a compute shader
    /// every frame and draws fog volumes into its slices: the executor's
    /// image kept the frame before's and the fog came out twice main's.
    /// A fill kernel's fill (`FILL_KERNEL`) of [base, base + len) with `c` in every element: each
    /// image the range covers whole cleared to it (its number class's reading of the four values:
    /// floats for float and normalized formats, the raw words for integer ones). The executor's
    /// images are their own, apart from the mirror the kernel stores into: before, only a zero
    /// fill was applied to them (`image_fill`, read back from the mirror), and the fog's froxel
    /// volume kept whatever its image held in the froxels its writer leaves, garbage among it,
    /// which the fog's scattering read as light (the picture going dark over a walk, 2026-11-30).
    /// The guest memory an image spans: main's record of it, or else the executor's own from its
    /// T# (`images::Reg::own_span`): main forgets the GPU's images at a level's reload.
    fn image_span(&mut self, k: &crate::gpu::images::ImageKey) -> Option<u64> {
        // (Native textures: main's cache holds none of the executor's images.)
        let main = if super::tex::on() { None } else { crate::gpu::images::with(|im| im.span_of(k).or_else(|| im.keys_at(k.base).iter().filter(|o| o.width == k.width && o.height == k.height).find_map(|o| im.span_of(o)))) };
        match main {
            Some(s) => Some(s),
            None => {
                let own = self.img.own_span(k);
                if own.is_some() {
                    self.stats.fill_own_span += 1;
                }
                own
            }
        }
    }

    fn image_fill_color(&mut self, base: u64, len: u64, c: FillElement, writer: u64) -> Result<(), String> {
        let end = base.saturating_add(len);
        let keys: Vec<crate::gpu::images::ImageKey> = self.img.images.keys().filter(|k| k.base >= base && k.base < end).copied().collect();
        // (The traced image's base inside the fill's range: the executor's images found there.)
        let t = trace_target().0;
        if t != 0 && base <= t && t < end && trace_target_on(self.flips) {
            let found: Vec<String> = keys.iter().map(|k| format!("{:#x} {}x{}x{} {:?}{}", k.base, k.width, k.height, k.layers, k.format, if k.ty3d { " 3D" } else { "" })).collect();
            let near: Vec<String> = self.img.images.keys().filter(|k| k.base <= t && t < k.base + 0x0200_0000).map(|k| format!("{:#x} {}x{}x{} {:?}", k.base, k.width, k.height, k.layers, k.format)).collect();
            crate::info!("native exec: trace target at flip {}: a fill op by {writer:016x} of [{base:#x}, +{len:#x}) runs: the executor's images based in it: [{}]; images starting at most 32 MiB before the target: [{}]", self.flips, found.join(", "), near.join(", "));
        }
        for k in keys {
            let span = self.image_span(&k);
            let Some(span) = span else {
                self.stats.fill_no_span += 1;
                continue;
            };
            let traced = k.base == trace_target().0 && trace_target_on(self.flips);
            // (The kernel writes every element of its range: each image the range covers whole.)
            if k.base + span > end {
                if traced {
                    crate::info!("native exec: trace target at flip {}: a fill by {writer:016x} of [{base:#x}, +{len:#x}) left out over {}x{}x{} {:?}: its {span:#x} bytes not covered whole", self.flips, k.width, k.height, k.layers, k.format);
                }
                continue;
            }
            let k = match self.img.writable_texels(&mut self.ex, &k) {
                Ok(k) => k,
                Err(e) => {
                    if traced {
                        crate::info!("native exec: trace target at flip {}: a fill by {writer:016x} of [{base:#x}, +{len:#x}) left out: no writable image ({e})", self.flips);
                    }
                    continue;
                }
            };
            if traced {
                crate::info!("native exec: trace target at flip {}: a fill by {writer:016x} of [{base:#x}, +{len:#x}) (an element of {} bytes {:02x?}, stride {}) over {}x{}x{} {:?}, span {span:#x}", self.flips, c.size, &c.bytes[..c.size as usize], c.stride, k.width, k.height, k.layers, k.format);
            }
            // (Each texel's bytes, the same in every texel when the element and the texel tile each
            // other: the clear value that writes them, for the formats whose clears are exact.)
            let unit = if crate::gpu::images::is_depth(k.format) { if matches!(k.format, ash::vk::Format::D16_UNORM | ash::vk::Format::D16_UNORM_S8_UINT) { 2 } else { 4 } } else { crate::gpu::images::texel_bytes(k.format) as usize };
            let Some(texel) = c.texel(unit) else {
                // (An element every `stride` bytes, a texel each: the texels the image's swizzle
                // puts at its offsets written alone. The title resets HBAO's history so, (1, 1)
                // every 256 bytes: one texel an 8x4 tile.)
                match self.img.strided_texels(&k, base, c.stride, c.size as usize, unit) {
                    Some(list) if !list.is_empty() => {
                        let Some(img) = self.img.images.get(&k) else { continue };
                        self.ex.store_texels(&img.n, &list[..], &c.bytes[..c.size as usize])?;
                        self.stats.fill_strided += 1;
                        static NS: AtomicU64 = AtomicU64::new(0);
                        if NS.fetch_add(1, Ordering::Relaxed) < 20 {
                            crate::info!("native exec: a fill by {writer:016x} of {base:#x}+{len:#x} (an element of {} bytes {:02x?} every {} bytes) writes {} texels of {:#x} {}x{}x{} {:?} at flip {}", c.size, &c.bytes[..c.size as usize], c.stride, list.len(), k.base, k.width, k.height, k.layers, k.format, self.flips);
                        }
                    }
                    _ => {
                        self.stats.fill_uneven += 1;
                        fill_skip_log(&k, &c, "its texels are not all alike");
                    }
                }
                continue;
            };
            let Some(img) = self.img.images.get(&k) else { continue };
            let zero = texel.iter().all(|&b| b == 0);
            let value = if zero && !crate::gpu::images::is_depth(k.format) { Some(TexelClear::Color(ash::vk::ClearColorValue { uint32: [0; 4] })) } else { texel_clear(k.format, &texel) };
            let Some(value) = value else {
                self.stats.fill_uneven += 1;
                fill_skip_log(&k, &c, "no exact clear of its format");
                continue;
            };
            match value {
                TexelClear::Depth(d) => self.ex.clear_image(&img.n, Some((d, 0)), None, 0, ash::vk::REMAINING_ARRAY_LAYERS)?,
                TexelClear::Color(v) => self.ex.clear_image(&img.n, None, Some(v), 0, ash::vk::REMAINING_ARRAY_LAYERS)?,
            }
            self.stats.fill_clears += 1;
            if !zero {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 20 {
                    crate::info!("native exec: a fill by {writer:016x} of {base:#x}+{len:#x} (an element of {} bytes, stride {}) clears {:#x} {}x{}x{} {:?} to the texel {:02x?} at flip {}", c.size, c.stride, k.base, k.width, k.height, k.layers, k.format, texel, self.flips);
                }
            }
        }
        Ok(())
    }

    /// `DS_NATIVE_EXEC_COND_LOG=<n>` (diagnosis), at a flip: every n-th flip, each COND_EXEC word
    /// the flip's dispatches and draws ran under, with how many, the executor's mirror's word once
    /// that work is done (what its conditional rendering read, an unbound page reading zero) and
    /// guest memory's word now; a mirror word of zero where guest memory's is not, at once.
    fn cond_log_tick(&mut self) {
        let every = cond_log_every();
        if every == 0 {
            return;
        }
        let seen = std::mem::take(&mut self.cond_seen);
        let mut list: Vec<(u64, (u32, u32))> = seen.into_iter().collect();
        list.sort();
        let mut lines: Vec<String> = Vec::new();
        let mut odd = false;
        for (a, (nd, ng)) in &list {
            let mut b = [0u8; 4];
            let mirror = if self.ex.mirror.contains(*a, 4) { self.ex.read(*a, &mut b).ok().map(|_| u32::from_le_bytes(b)) } else { None };
            let guest = if readable(*a & !0xFFF, PAGE) { Some(unsafe { std::ptr::read_volatile(*a as *const u32) }) } else { None };
            if mirror == Some(0) && guest.is_some_and(|g| g != 0) || mirror.is_none() {
                odd = true;
            }
            lines.push(format!("{a:#x}: {nd} dispatches, {ng} draws, mirror {}, guest {}", mirror.map_or("-".to_string(), |v| format!("{v:#x}")), guest.map_or("-".to_string(), |v| format!("{v:#x}"))));
        }
        if self.flips % every == 0 || odd {
            static ODD: AtomicU64 = AtomicU64::new(0);
            if !odd || ODD.fetch_add(1, Ordering::Relaxed) < 100 {
                crate::info!("native exec: COND_EXEC words at flip {}{}: {}", self.flips, if odd { " (a mirror word unlike guest memory's)" } else { "" }, if lines.is_empty() { "none".to_string() } else { lines.join("; ") });
            }
        }
    }

    fn image_fill(&mut self, base: u64, len: u64, value: Option<u32>, writer: u64) -> Result<(), String> {
        let end = base.saturating_add(len);
        let keys: Vec<crate::gpu::images::ImageKey> = self.img.images.keys().filter(|k| k.base >= base && k.base < end).copied().collect();
        for k in keys {
            let span = self.image_span(&k);
            let Some(span) = span else {
                self.stats.fill_no_span += 1;
                continue;
            };
            // (A CP fill writes every byte of its range: each image it covers is filled, however
            // large the fill. A program's write names a range that may be a pool it writes part of:
            // only an image of about the range's size. The game clears its frame's transient memory
            // with large fills, 18 MiB over the fog's volume and the bloom's mips at the gate.)
            let traced = k.base == trace_target().0 && trace_target_on(self.flips);
            if !(k.base + span <= end && (value.is_some() || len <= 2 * span + (64 << 10))) {
                if traced {
                    crate::info!("native exec: trace target at flip {}: a write or fill by {writer:016x} of [{base:#x}, +{len:#x}) (value {value:?}) left out over {}x{}x{} {:?}: not covered whole or too large a range (span {span:#x})", self.flips, k.width, k.height, k.layers, k.format);
                }
                continue;
            }
            let zero = match value {
                Some(v) => v == 0,
                None => {
                    let probes = [k.base, k.base + span / 2, k.base + span.saturating_sub(256)].map(|a| (a & !3, 256u64));
                    let dk = (k, writer);
                    match (predict(), self.fill_decisions.get(&dk).copied()) {
                        (true, Some(z)) => {
                            self.stats.fill_predicted += 1;
                            self.check_later(ProbeWhat::Fill(dk, z), &probes);
                            z
                        }
                        _ => {
                            let mut all = true;
                            for (at, n) in probes {
                                let mut buf = [0u8; 256];
                                if !in_span(at, n) || self.ex.read(at, &mut buf).is_err() || buf.iter().any(|&x| x != 0) {
                                    all = false;
                                    break;
                                }
                            }
                            if predict() {
                                self.fill_decisions.insert(dk, all);
                            }
                            all
                        }
                    }
                }
            };
            if !zero {
                self.stats.fill_not_zero += 1;
                continue;
            }
            let img = &self.img.images[&k].n;
            // (Over main's memory: main's own fill writes it.)
            if img.shared {
                if traced {
                    crate::info!("native exec: trace target at flip {}: a zero fill by {writer:016x} of [{base:#x}, +{len:#x}) left out: the image stands over main's memory", self.flips);
                }
                continue;
            }
            if traced {
                crate::info!("native exec: trace target at flip {}: a zero fill by {writer:016x} of [{base:#x}, +{len:#x}) clears {}x{}x{} {:?}", self.flips, k.width, k.height, k.layers, k.format);
            }
            if crate::gpu::images::is_depth(k.format) {
                self.ex.clear_image(img, Some((0.0, 0)), None, 0, ash::vk::REMAINING_ARRAY_LAYERS)?;
            } else {
                self.ex.clear_image(img, None, Some(ash::vk::ClearColorValue { uint32: [0; 4] }), 0, ash::vk::REMAINING_ARRAY_LAYERS)?;
            }
            self.stats.fill_clears += 1;
            if trace_fills() {
                self.order.push((self.seq, self.cur_queue, format!("a zero fill of {base:#x}+{len:#x} clears {:#x} {}x{}x{} {:?}", k.base, k.width, k.height, k.layers, k.format)));
            }
        }
        Ok(())
    }

    /// A run's member (`shadow::item_runs`) right after its run's dispatch on the same queue: its
    /// run's first as `place` placed it, with the member's own words over it (`record::MemberParts`)
    /// and its own buffers placed, every load's words as the executor patched them, and its run's
    /// pipeline. Its T#s, image classes, pipeline key and views are its first's. `Err(d)` where it
    /// runs as any dispatch. With `check` the full path's words beside it, taken where they differ.
    fn dispatch_member(&mut self, mut d: Disp) -> Result<Result<(), String>, Disp> {
        let run = d.rec.pre.run;
        let after = self.member_tpl.as_ref().is_some_and(|t| t.run == run && t.op_n + 1 == self.op_n && t.queue == self.cur_queue);
        // (Right after its first: its words as placed are the executor's last, taken now whatever
        // follows, so that a member run whole keeps its run.)
        if after && self.member_tpl.as_ref().is_some_and(|t| t.placed.is_none()) {
            let placed = self.rec_bufs[0].clone();
            if let Some(t) = self.member_tpl.as_mut() {
                t.placed = Some(placed);
            }
        }
        let ok = after && d.cond.is_none() && d.snap.is_none() && matches!(d.groups, Groups::Direct(_)) && order_watch().is_none() && !trace_read() && !skipped_prog(d.prog.hash);
        if !ok {
            return Err(d);
        }
        let (key, pkey) = match self.member_tpl.as_ref() {
            Some(t) => (t.key, t.pkey),
            None => return Err(d),
        };
        if !self.pipes.get(&key).is_some_and(|p| p.is_some()) {
            return Err(d);
        }
        let pre = d.rec.pre.clone();
        let Some(m) = pre.member.as_deref() else { return Err(d) };
        let mut rec = std::mem::take(&mut self.rec_bufs[0]);
        {
            let placed: &[u32] = self.member_tpl.as_ref().and_then(|t| t.placed.as_deref()).unwrap_or(&[]);
            let words = d.rec.words();
            let fits = placed.len() == words.len() && m.words.iter().all(|&(a, b)| a <= b && b as usize <= words.len()) && d.rec.srcs().loads.iter().all(|&(at, _, n)| (at + n) as usize <= words.len());
            if !fits {
                self.rec_bufs[0] = rec;
                return Err(d);
            }
            rec.clear();
            rec.extend_from_slice(placed);
            for &(a, b) in &m.words {
                rec[a as usize..b as usize].copy_from_slice(&words[a as usize..b as usize]);
            }
            // (Every load's words as the executor patched them before it ran, not only its own.)
            for &(at, _, n) in &d.rec.srcs().loads {
                rec[at as usize..(at + n) as usize].copy_from_slice(&words[at as usize..(at + n) as usize]);
            }
        }
        if !m.res.is_empty() {
            if let Err(e) = self.ex.place_res(d.w, &d.prog.plan, &mut rec, &m.res) {
                self.rec_bufs[0] = rec;
                return Ok(Err(e));
            }
        }
        if super::shadow::item_runs() == 2 {
            if continuous() && !d.prog.layout.handles.is_empty() {
                self.redo_tsharps(d.w, &mut d.rec, d.snap);
            }
            let mut full = d.rec.words().to_vec();
            if self.ex.place(d.w, &d.prog.plan, &mut full).is_ok() && full.len() == rec.len() {
                let differ: Vec<usize> = (0..rec.len()).filter(|&i| rec[i] != full[i]).collect();
                if differ.is_empty() {
                    ITEM_RUNS_X[2].fetch_add(1, Ordering::Relaxed);
                } else {
                    let k = ITEM_RUNS_X[3].fetch_add(1, Ordering::Relaxed);
                    if k < 24 {
                        let at: Vec<String> = differ.iter().take(6).map(|&i| format!("@{i} {:#x} (full {:#x})", rec[i], full[i])).collect();
                        crate::info!("native exec: item runs: a member of {:016x} at flip {} unlike the full path's words (taken instead): {} words [{}]; its own words {:?}, resources {:?}", d.prog.hash, self.flips, differ.len(), at.join(", "), m.words, m.res);
                    }
                    rec.clear();
                    rec.extend_from_slice(&full);
                }
            }
        }
        if self.streak.0 == pkey {
            self.streak.1 += 1;
        } else {
            self.streak = (pkey, 1);
        }
        let Some(pipe) = self.pipes.get(&key).and_then(|p| p.as_ref()) else {
            self.rec_bufs[0] = rec;
            return Err(d);
        };
        self.ex.when = None;
        {
            let (h, q, g) = (d.prog.hash, self.cur_queue, d.groups);
            self.img.note_frame_op(|| format!("dispatch {h:016x} queue {q:#x} groups {}", match g { Groups::Direct(g) => format!("{g:?}"), Groups::Indirect(a) => format!("indirect {a:#x}") }));
        }
        self.ex.rec_loads[0] = std::mem::take(&mut d.own_loads);
        // (Its own written ranges, `shadow::item_runs_written`: noted as the full path notes a
        // dispatch's, then its run's with them.)
        if alone() && !d.wb.is_empty() {
            wbc_note(&mut self.stats, self.ex.wbc_on, self.flips, d.prog.hash, &d.wb);
            if d.prog.hash == CS_MEMSET32 && ::native::exec::clear_reads_on() {
                clear_mark(&d.wb);
            }
            if d.prog.hash == CS_MEMSET32 && clear_hold() > 0 && exact_wb() {
                clear_learn(&mut self.clear_ranges, self.flips, &d.wb);
            }
            self.img.note_buffer_stores(&d.wb, d.prog.hash);
            let r = exact_split(&d.wb, pipe.marked);
            self.wb_pending.extend_from_slice(&r);
            if SYNC_UPS.load(Ordering::Relaxed) {
                for &(a, n) in &d.wb {
                    self.gpu_dirty.add(a >> 12, (a + n + PAGE - 1) >> 12);
                    self.dirty_gather.add(a >> 12, (a + n + PAGE - 1) >> 12);
                    if self.ex.lanes_active() {
                        self.dirty_by_lane[self.ex.cur_lane()].add(a >> 12, (a + n + PAGE - 1) >> 12);
                    }
                }
            }
        }
        self.ex.disp_writes = std::mem::take(&mut d.wb);
        if let Some(t) = self.member_tpl.as_ref() {
            self.ex.disp_writes.extend_from_slice(&t.wb);
        }
        let r = self.ex.dispatch(pipe, &rec, d.groups);
        self.ex.disp_writes.clear();
        self.ex.checkpoint(d.prog.hash, false);
        self.img.probe_after(&mut self.ex);
        if !d.prog.layout.handles.is_empty() {
            self.img.trace_after(&mut self.ex, &d.prog.layout, &rec, d.prog.hash);
        }
        self.ex.rec_loads[0].clear();
        self.rec_bufs[0] = rec;
        if let Some(t) = self.member_tpl.as_mut() {
            t.op_n = self.op_n;
        }
        drop(pre);
        let Disp { rec: RecRef { pre, .. }, .. } = d;
        if grave_on() {
            self.grave.push(pre);
            if self.grave.len() >= GRAVE_BATCH {
                self.grave_flush();
            }
        }
        if r.is_ok() {
            self.stats.dispatches += 1;
            ITEM_RUNS_X[1].fetch_add(1, Ordering::Relaxed);
        }
        Ok(r)
    }

    fn dispatch(&mut self, mut d: Disp) -> Result<(), String> {
        // (A run's member right after its run's dispatch: over its first as placed, `dispatch_member`.)
        if d.rec.pre.member.is_some() {
            match self.dispatch_member(d) {
                Ok(r) => return r,
                Err(back) => d = back,
            }
        }
        let (run, is_member) = (d.rec.pre.run, d.rec.pre.member.is_some());
        if let Some((consumer, producer)) = order_watch() {
            if d.prog.hash == producer {
                self.stats.ow_prod += 1;
            } else if d.prog.hash == consumer {
                if self.stats.ow_prod == self.stats.ow_seen {
                    self.stats.ow_early += 1;
                    if self.stats.ow_early <= 40 {
                        crate::warn!("native exec: order watch at flip {}: {consumer:016x} ran on queue {:#x} with no run of {producer:016x} since its last ({} so far); its queue's last passed wait: {}", self.flips, self.cur_queue, self.stats.ow_early, self.stats.last_wait_why.get(&self.cur_queue).cloned().unwrap_or_default());
                    }
                }
                self.stats.ow_seen = self.stats.ow_prod;
            }
        }
        if continuous() && !d.prog.layout.handles.is_empty() {
            self.redo_tsharps(d.w, &mut d.rec, d.snap);
            self.note_null_tsharps(d.prog, d.rec.words());
        }
        // (`DS_NATIVE_EXEC_TRACE` with `DS_NATIVE_EXEC_TRACE_READ=1`: a traced dispatch's buffer
        // ranges as it will read them, the mirror's first words now, beside the walk's guest
        // memory the trace logged: GPU-written inputs (a work list's count) seen from this side.)
        if trace_read() && super::images::traced(d.prog.hash) && self.img.title_flip >= super::images::trace_from() && self.stats.read_traces < if trace_read_light() { 400 } else { 64 } {
            self.stats.read_traces += 1;
            let ranges = d.w.buffer_ranges(d.rec.user(), d.rec.code(), &mut super::shadow::Guest);
            let mut parts: Vec<String> = Vec::new();
            for (r, base, size) in ranges {
                let n = size.min(32) as usize & !3;
                if n == 0 || !self.ex.mirror.contains(base, n as u64) {
                    continue;
                }
                let mut b = vec![0u8; n];
                if self.ex.read(base, &mut b).is_ok() {
                    let w: Vec<String> = b.chunks_exact(4).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
                    // (The whole range, up to 1 MiB: its NaN floats in the mirror, and its dwords
                    // unlike guest memory's now, the first of them.)
                    let all = (size.min(1 << 20) as usize) & !3;
                    let mut whole = vec![0u8; all];
                    let more = if all > 0 && self.ex.mirror.contains(base, all as u64) && self.ex.read(base, &mut whole).is_ok() {
                        let mine: Vec<u32> = whole.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        let nan = mine.iter().filter(|&&x| x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0).count();
                        let cmp = if readable(base, all as u64) {
                            let g = unsafe { std::slice::from_raw_parts(base as *const u32, all / 4) };
                            let differ: Vec<usize> = (0..mine.len()).filter(|&i| mine[i] != g[i]).collect();
                            match differ.first() {
                                Some(&i) => format!(", {} dwords unlike guest memory's (the first at +{:#x}: {:#x}, guest {:#x})", differ.len(), 4 * i, mine[i], g[i]),
                                None => ", as guest memory's".to_string(),
                            }
                        } else {
                            String::new()
                        };
                        // (Which NaN words: the commonest values and the first offsets, a fill
                        // pattern told from computed NaN or leftover data.)
                        let mut seen: HashMap<u32, usize> = HashMap::new();
                        let mut at: Vec<String> = Vec::new();
                        for (i, &x) in mine.iter().enumerate() {
                            if x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0 {
                                *seen.entry(x).or_insert(0) += 1;
                                if at.len() < 4 {
                                    at.push(format!("+{:#x}", 4 * i));
                                }
                            }
                        }
                        let mut top: Vec<(u32, usize)> = seen.into_iter().collect();
                        top.sort_by(|a, b| b.1.cmp(&a.1));
                        let which = if nan == 0 {
                            String::new()
                        } else {
                            format!(" ({} at {}; {} values, the commonest {})", nan, at.join(" "), top.len(), top.iter().take(3).map(|(v, n)| format!("{v:#x} x{n}")).collect::<Vec<_>>().join(", "))
                        };
                        format!(" {nan} NaN dwords{which}{cmp}")
                    } else {
                        String::new()
                    };
                    parts.push(format!("r{r} {base:#x}+{size:#x} [{}]{more}", w.join(" ")));
                }
            }
            crate::info!("native exec: trace {:016x} before it runs, the mirror: {}", d.prog.hash, parts.join("; "));
        }
        // (`DS_NATIVE_EXEC_TRACE` with `DS_NATIVE_EXEC_TRACE_READ=1`, from the title's flip
        // `DS_NATIVE_EXEC_TRACE_FROM`: a traced dispatch's scalar-load words as its record holds
        // them when it runs (the walk's, or a snapshot's where it copied them), floats where they
        // look like ones, and guest memory's words now where they differ: constants the program
        // computes from, seen from this side.)
        if trace_read() && super::images::traced(d.prog.hash) && self.img.title_flip >= super::images::trace_from() && self.stats.load_traces < 400 {
            self.stats.load_traces += 1;
            let show = |w: u32| {
                let f = f32::from_bits(w);
                if w == 0 || (f.is_finite() && f.abs() >= 1e-6 && f.abs() < 1e8) { format!("{f}") } else { format!("{w:#x}") }
            };
            let mut parts: Vec<String> = Vec::new();
            for (at, a, n) in d.w.load_sources(d.rec.user(), d.rec.code(), &mut super::shadow::Guest) {
                let mine: Vec<u32> = (0..n as usize).filter_map(|k| d.rec.words().get(at as usize + k).copied()).collect();
                let now = if readable(a & !3, 4 * n as u64) { unsafe { std::slice::from_raw_parts((a & !3) as *const u32, n as usize) }.to_vec() } else { Vec::new() };
                let differ: Vec<String> = mine.iter().zip(&now).enumerate().filter(|(_, (x, y))| x != y).map(|(k, (_, y))| format!("+{:#x} {}", 4 * k, show(*y))).collect();
                parts.push(format!("{a:#x} [{}]{}", mine.iter().map(|&w| show(w)).collect::<Vec<_>>().join(" "), if differ.is_empty() { String::new() } else { format!(" (guest now: {})", differ.join(", ")) }));
            }
            // (And the words that come from the mirror on the GPU instead, `own_loads`: the
            // mirror's words now, read before the frame's work runs.)
            let mut own: Vec<String> = Vec::new();
            for &(at, a, n) in &d.own_loads {
                let mut b = vec![0u8; 4 * n as usize];
                let words = if self.ex.mirror.contains(a & !3, 4 * n as u64) && self.ex.read(a & !3, &mut b).is_ok() {
                    b.chunks_exact(4).map(|c| show(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect::<Vec<_>>().join(" ")
                } else {
                    "unread".to_string()
                };
                own.push(format!("@{at} {a:#x} [{words}]"));
            }
            crate::info!("native exec: trace {:016x} at flip {}, its load words (snapshot {:?}): {}; from the mirror ({}): {}", d.prog.hash, self.img.title_flip, d.snap, parts.join("; "), d.own_loads.len(), own.join("; "));
        }
        // (The classes its images' views have, the T#s' own: the module typed by them, a
        // pipeline per signature.)
        let mut classes = self.image_classes(&d.prog.layout, d.rec.words());
        variant_entries(d.prog, d.w, d.rec.words(), &d.rec.srcs().formats, d.rec.srcs().lod_counted, &mut classes);
        let pkey = (d.prog.id, d.wave64, d.local, d.rsrc2, class_key(&classes));
        // (Small direct dispatches of a program seen `STREAK_BATCH` times in a row: its batched
        // pipeline, their runs one dispatch each, `Exec::dispatch`; `DS_NATIVE_EXEC_RUNS=0`: none.)
        let small = matches!(d.groups, Groups::Direct(g) if g[1] == 1 && g[2] == 1 && g[0] >= 1 && g[0] <= ::native::exec::RUN_SMALL) && d.cond.is_none() && runs_for(d.prog.hash);
        if small && runs_on() {
            if self.streak.0 == pkey {
                self.streak.1 += 1;
            } else {
                self.streak = (pkey, 1);
            }
            if self.streak.1 >= STREAK_BATCH && self.batchable.insert(pkey) && self.batchable.len() <= 80 {
                crate::info!("native exec: program {:016x} (group {:?}) made batched at flip {}: its small dispatches join runs", d.prog.hash, d.local, self.flips);
            }
        } else {
            self.streak.1 = 0;
        }
        let mut batched = small && runs_on() && alone() && self.batchable.contains(&pkey);
        // (A batched pipeline not made yet and not done on a worker: begun there, the dispatch made
        // alone through the program's own pipeline meanwhile, the batched one taken at a later
        // dispatch once done. A run only saves work: nothing waits for one (NATIVE-DESIGN.md 9:
        // batched variants were 54 of the 3,321 compute variants play met, none prepared).)
        if batched && batch_later() && !self.pipes.contains_key(&(pkey.0, pkey.1, pkey.2, pkey.3, pkey.4, true)) {
            let k = PreKey::Cs((pkey.0, pkey.1, pkey.2, pkey.3, pkey.4, true));
            let done = self.prebuild.as_ref().is_some_and(|p| p.done.0.lock().contains_key(&k));
            if !done {
                if self.prebuild.is_none() && prebuild_on() {
                    self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
                }
                let spec = self.pipe_spec(&d, &classes, true);
                if let Some(pb) = self.prebuild.as_mut() {
                    if !pb.inflight.contains(&k) && pb.begin(k, 3) {
                        let _ = pb.tx_prep.send((k, PreJob::Cs(d.prog, spec)));
                    }
                    batched = false;
                    self.stats.batch_later += 1;
                }
            }
        }
        let mut key = (pkey.0, pkey.1, pkey.2, pkey.3, pkey.4, batched);
        // (Step 2, `general_on`: a variant not made yet and not done on a worker, its program's
        // general form used meanwhile (made here at its miss if new), the variant begun in the
        // background if no one began it, and taken at a later dispatch once done.)
        if general_on() && !self.pipes.contains_key(&key) {
            let gclasses = general_of(d.prog, &classes);
            if gclasses != classes {
                let k = PreKey::Cs(key);
                let done = self.prebuild.as_ref().is_some_and(|p| p.done.0.lock().contains_key(&k));
                if !done {
                    if self.prebuild.is_none() && prebuild_on() {
                        self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
                    }
                    let spec = self.pipe_spec(&d, &classes, batched);
                    if let Some(pb) = self.prebuild.as_mut() {
                        if !pb.inflight.contains(&k) && pb.begin(k, 3) {
                            let _ = pb.tx_prep.send((k, PreJob::Cs(d.prog, spec)));
                        }
                    }
                    if self.prebuild.is_some() {
                        key = (pkey.0, pkey.1, pkey.2, pkey.3, class_key(&gclasses), batched);
                        self.stats.dyn_uses[0] += gclasses.iter().any(|&(r, _)| r == DYN_FORM) as u64;
                        classes = gclasses;
                        self.stats.general_uses += 1;
                    }
                }
            }
        }
        if !self.pipes.contains_key(&key) {
            // (The queued work's other missing pipelines started on the workers first.)
            self.miss_note(PreKey::Cs(key));
            // (Kept for the preparation of later runs, `prep`.)
            super::prep::note(&super::prep::Variant::Cs { prog: d.prog.id, wave64: d.wave64, local: d.local, rsrc2: d.rsrc2, classes: classes.clone(), batched });
            let spec = self.pipe_spec(&d, &classes, batched);
            CUR_PIPE_PROG.store(d.prog.hash, Ordering::Relaxed);
            // (Built ahead on a worker, `Prebuild`: taken, or waited for while it is being built.)
            let (began, seen) = self.prebuild.as_ref().map_or((None, false), |p| (p.began.get(&PreKey::Cs(key)).copied(), p.seen.contains(&d.prog.id)));
            let pre = self.prebuild.as_mut().and_then(|p| p.take(&PreKey::Cs(key))).and_then(|(o, w)| match o {
                PreOut::Cs(r) => Some((r, w)),
                PreOut::Gfx(_) | PreOut::Missing => None,
            });
            let what = || format!("cs {:016x} (group {:?}{})", d.prog.hash, d.local, if batched { ", batched" } else { "" });
            let inline = pre.is_none();
            let made = match pre {
                Some((r, waited)) => {
                    self.stats.prebuilt += 1;
                    self.stats.prebuild_wait += waited;
                    if self.stats.prebuilt <= 40 || waited >= Duration::from_millis(50) && self.stats.prebuilt % 10 == 0 {
                        crate::info!("native exec: program {:016x}'s pipeline taken built ahead at flip {} (waited {:.1} ms for it; built in {:.1} ms on a worker)", d.prog.hash, self.flips, waited.as_secs_f64() * 1e3, r.as_ref().map_or(0.0, |b| b.made_in.as_secs_f64() * 1e3));
                    }
                    if waited >= Duration::from_micros(100) {
                        self.stats.cs_waits += 1;
                        note_pipe_wait(&what(), waited, began, r.as_ref().map_or(Default::default(), |b| (b.made_in, b.translated_in, b.cpu_in)));
                    }
                    r.and_then(|b| self.ex.pipe_from(b))
                }
                None => self.ex.pipe(d.prog.hash, &d.prog.insts, &d.prog.plan, &spec),
            };
            let p = match made {
                Ok(p) => {
                    if inline {
                        self.stats.cs_inline += p.made_in;
                        self.stats.cs_inline_n += 1;
                        note_pipe_inline(&what(), p.made_in, p.translated_in, &self.unbegun_why(seen, "program"));
                    }
                    self.stats.pipes += 1;
                    self.stats.compile += p.made_in;
                    self.stats.translate += p.translated_in;
                    if p.heavy > 0 {
                        crate::warn!("native exec: alone mode: exact write-backs: program {:016x}'s marked module has {} blocks (over {}): made unmarked, its stores written back by range", d.prog.hash, p.heavy, ::native::exec::MARKED_BLOCKS_MAX);
                    }
                    self.note_pipe(d.prog.hash, 0, p.made_in, p.translated_in);
                    // (A traced program's translation: the group, its spec's modes and the ones the
                    // translation chose.)
                    if super::images::traced(d.prog.hash) {
                        crate::info!("native exec: trace {:016x}: pipeline for group {:?}, wave64 {}, rsrc2 {:#x}, spec per-lane {} lockstep off {} subgroup waves {}: {}", d.prog.hash, d.local, d.wave64, d.rsrc2, spec.per_lane, spec.lockstep_off, spec.sg_waves, p.modes);
                    }
                    Some(p)
                }
                Err(e) => {
                    if self.stats.no_pipe < 8 {
                        crate::warn!("native exec: program {:016x} (group {:?}): no pipeline: {e}", d.prog.hash, d.local);
                    }
                    None
                }
            };
            self.pipes.insert(key, p);
        }
        let Some(pipe) = self.pipes.get(&key).and_then(|p| p.as_ref()) else {
            self.stats.no_pipe += 1;
            return Ok(());
        };
        // (Alone mode: the ranges it writes, for the next effect's write-backs.)
        if alone() && !d.wb.is_empty() {
            wbc_note(&mut self.stats, self.ex.wbc_on, self.flips, d.prog.hash, &d.wb);
            if d.prog.hash == CS_MEMSET32 && ::native::exec::clear_reads_on() {
                clear_mark(&d.wb);
            }
            if d.prog.hash == CS_MEMSET32 && clear_hold() > 0 && exact_wb() {
                clear_learn(&mut self.clear_ranges, self.flips, &d.wb);
            }
            self.img.note_buffer_stores(&d.wb, d.prog.hash);
            let r = exact_split(&d.wb, pipe.marked);
            self.wb_pending.extend_from_slice(&r);
            if SYNC_UPS.load(Ordering::Relaxed) {
                for &(a, n) in &d.wb {
                    self.gpu_dirty.add(a >> 12, (a + n + PAGE - 1) >> 12);
                    self.dirty_gather.add(a >> 12, (a + n + PAGE - 1) >> 12);
                    if self.ex.lanes_active() {
                        self.dirty_by_lane[self.ex.cur_lane()].add(a >> 12, (a + n + PAGE - 1) >> 12);
                    }
                }
            }
        }
        let mut rec = d.rec.into_vec_in(std::mem::take(&mut self.rec_bufs[0]), grave_on().then_some(&mut self.grave));
        let t0 = Tick::now();
        self.ex.place(d.w, &d.prog.plan, &mut rec)?;
        let t1 = Tick::now();
        self.stats.t_place += t1 - t0;
        if !d.prog.layout.handles.is_empty() {
            if let Err(e) = self.img.prepare(&mut self.ex, &d.prog.layout, &rec, d.prog.hash) {
                self.stats.no_views += 1;
                return Err(format!("program {:016x}: its images: {e}", d.prog.hash));
            }
        }
        let t2 = Tick::now();
        self.stats.t_views += t2 - t1;
        // (An indirect dispatch's group count as the executor's memory holds it: past 2^24
        // groups it is not the console's work. In 2-1 such a dispatch ran the executor's GPU
        // for minutes and its device was then often lost: left out and said, the rest of the
        // frame run.)
        if let (Groups::Indirect(a), true) = (d.groups, guard_read() || super::images::traced(d.prog.hash)) {
            let mut b = [0u8; 12];
            if self.ex.mirror.contains(a & !3, 12) && self.ex.read(a & !3, &mut b).is_ok() {
                let g: Vec<u64> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64).collect();
                let huge = g[0].saturating_mul(g[1]).saturating_mul(g[2]) > 1 << 24;
                // (Beside it, guest memory now (main's, after the frame's flip) and the queues
                // whose CP writes target its first dword: where a wrong count came from.)
                // (A traced program's count unlike guest memory's now is counted and its first
                // 32 said whatever the trace's budget: an early read finds zeros as often as a
                // stale record.)
                let guest: Option<Vec<u64>> = readable(a & !3, 12).then(|| unsafe { std::slice::from_raw_parts((a & !3) as *const u32, 3) }.iter().map(|&w| w as u64).collect());
                let is_traced = super::images::traced(d.prog.hash);
                let unlike = is_traced && guest.as_ref().is_some_and(|v| *v != g);
                if unlike {
                    self.stats.args_unlike += 1;
                }
                let traced = is_traced && self.stats.read_traces < 256;
                if (huge && self.stats.huge_groups < 16) || traced || (unlike && self.stats.args_unlike <= 32) {
                    if traced {
                        self.stats.read_traces += 1;
                    }
                    let now = guest.as_ref().map_or("unreadable".to_string(), |v| format!("{:08x} {:08x} {:08x}", v[0], v[1], v[2]));
                    let cp = self.writers.get(&(a & !3)).map_or("none".to_string(), |q| format!("{q:x?}"));
                    let lw = self.last_wait.get(&self.cur_queue).cloned().unwrap_or_else(|| "none".to_string());
                    crate::info!("native exec: program {:016x} at flip {} on queue {:#x}: its indirect group count at {a:#x} in the executor's memory [{:08x} {:08x} {:08x}], guest memory now [{now}], CP writers of it {cp}; its queue's last wait passed: {lw}{}", d.prog.hash, self.flips, self.cur_queue, g[0], g[1], g[2], if huge { ": left out" } else { "" });
                }
                if huge {
                    self.stats.huge_groups += 1;
                    return Ok(());
                }
            }
        }
        // (`DS_NATIVE_EXEC_SKIP=<hash>+<hash>`: those programs prepared and traced but not
        // dispatched, their storage images read after as if they had run: what the dispatch
        // itself changes told from what changes around it.)
        if skipped_prog(d.prog.hash) {
            if !d.prog.layout.handles.is_empty() {
                self.img.trace_after(&mut self.ex, &d.prog.layout, &rec, d.prog.hash);
            }
            return Ok(());
        }
        self.ex.when = d.cond;
        if let (Some(a), true) = (d.cond, cond_log_every() > 0) {
            self.cond_seen.entry(a).or_default().0 += 1;
        }
        {
            let (h, q, g) = (d.prog.hash, self.cur_queue, d.groups);
            self.img.note_frame_op(|| format!("dispatch {h:016x} queue {q:#x} groups {}", match g { Groups::Direct(g) => format!("{g:?}"), Groups::Indirect(a) => format!("indirect {a:#x}") }));
        }
        // (Moved, not cloned: neither is read after this.)
        self.ex.rec_loads[0] = std::mem::take(&mut d.own_loads);
        // (Its written ranges: a later dispatch of its run whose record's words they hold begins a
        // new run, `Exec::disp_writes`.)
        let wb_first = (run != 0 && !is_member).then(|| d.wb.clone());
        self.ex.disp_writes = std::mem::take(&mut d.wb);
        // (A member run as any dispatch: its run's written ranges, its first's, `dispatch_member`.)
        if is_member {
            if let Some(t) = self.member_tpl.as_ref().filter(|t| t.run == run) {
                self.ex.disp_writes.extend_from_slice(&t.wb);
            }
        }
        let r = self.ex.dispatch(pipe, &rec, d.groups);
        self.ex.disp_writes.clear();
        self.ex.checkpoint(d.prog.hash, false);
        self.img.probe_after(&mut self.ex);
        if !d.prog.layout.handles.is_empty() {
            self.img.trace_after(&mut self.ex, &d.prog.layout, &rec, d.prog.hash);
        }
        self.ex.when = None;
        self.ex.rec_loads[0].clear();
        self.rec_bufs[0] = rec;
        if self.grave.len() >= GRAVE_BATCH {
            self.grave_flush();
        }
        r?;
        // (An item run's first: its members go over it, `dispatch_member`; a member run whole: its run
        // goes on while its first's words are kept.)
        if run != 0 {
            if let Some(wb) = wb_first {
                self.member_tpl = Some(MemberTpl { run, key, pkey, op_n: self.op_n, queue: self.cur_queue, wb, placed: None });
            } else if let Some(t) = self.member_tpl.as_mut().filter(|t| t.run == run && t.placed.is_some()) {
                t.op_n = self.op_n;
            } else {
                self.member_tpl = None;
            }
            if is_member {
                ITEM_RUNS_X[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.stats.t_record += t2.elapsed();
        self.stats.dispatches += 1;
        Ok(())
    }

    /// (`d` in its box: moved out of it, ~1.4% of the executor's thread at the level load went to
    /// copying the op, run -215126.)
    fn draw(&mut self, mut d: Box<DrawOp>) -> Result<(), String> {
        if continuous() {
            // (The records and user data borrowed, not copied, a draw: `DrawOp`'s fields apart.)
            if !d.vs.0.layout.handles.is_empty() {
                self.redo_tsharps(d.vs.1, &mut d.vs.2, d.snap);
                self.note_null_tsharps(d.vs.0, d.vs.2.words());
            }
            if let Some(ps) = d.ps.as_mut() {
                if !ps.0.layout.handles.is_empty() {
                    self.redo_tsharps(ps.1, &mut ps.2, d.snap);
                    self.note_null_tsharps(ps.0, ps.2.words());
                }
            }
        }
        let t0 = Tick::now();
        // (`DS_NATIVE_EXEC_TRACE` with `DS_NATIVE_EXEC_TRACE_READ=1`: a traced pixel program's
        // draw, its depth and stencil state and the executor's stencil now.)
        if trace_read() && d.ps.as_ref().is_some_and(|x| super::images::traced(x.0.hash)) {
            let y = &d.plan.dynamic;
            let mut now = String::from("no depth-stencil target");
            if let Some((s, has_s)) = d.plan.depth.as_ref() {
                let k = self.img.resolved(&s.key);
                now = format!("target {:#x} {:?} (stencil {has_s})", s.key.base, s.key.format);
                if *has_s {
                    if let Some(img) = self.img.images.get(&k).map(|r| &r.n) {
                        match self.ex.read_stencil(img, s.mip, s.slice) {
                            Ok(b) => {
                                let mut hist = [0u64; 256];
                                for &x in &b {
                                    hist[x as usize] += 1;
                                }
                                let mut top: Vec<(usize, u64)> = hist.iter().copied().enumerate().filter(|&(_, n)| n > 0).collect();
                                top.sort_by(|a, b| b.1.cmp(&a.1));
                                let t: Vec<String> = top.iter().take(6).map(|(v, n)| format!("{v:#x}: {n}")).collect();
                                now.push_str(&format!("; the executor's stencil now: {}", t.join(", ")));
                            }
                            Err(e) => now.push_str(&format!("; stencil not read: {e}")),
                        }
                    }
                }
            }
            crate::info!("native exec: trace draw ps {:016x}: depth test {} write {} op {:?}; stencil test {} front {:?} back {:?}; {now}", d.ps.as_ref().map_or(0, |x| x.0.hash), y.z_test, y.z_write, y.z_op, y.s_test, y.stencil[0], y.stencil[1]);
        }
        if depth_bisect_on() && d.plan.depth.as_ref().is_some_and(|(s, _)| s.key.base == trace_depth()) {
            self.depth_draws += 1;
            if self.depth_draws > self.bisect[2] {
                return Ok(());
            }
        }
        // (`DS_NATIVE_EXEC_TRACE_DEPTH`: the inputs as this draw reads them: the mirror after the
        // work before it, `{n}-x-<name>-<address>.bin` beside the walk's.)
        if let (Some((n, list)), Some(dir)) = (d.xdump.as_ref(), crate::run_dir()) {
            let dir = dir.join("draws");
            for (name, a, len) in list {
                if *len == 0 || *len > (64 << 20) || !self.ex.mirror.contains(*a, *len) {
                    continue;
                }
                let mut v = vec![0u8; *len as usize];
                if self.ex.read(*a, &mut v).is_ok() {
                    let _ = std::fs::write(dir.join(format!("{n}-x-{name}-{a:x}.bin")), &v);
                }
            }
        }
        let p = &d.plan;
        if let Some((s, _)) = p.depth.as_ref().filter(|(s, _)| trace_depth() != 0 && s.key.base == trace_depth()) {
            let y = &p.dynamic;
            let v = y.viewport;
            crate::info!(
                "native exec: trace depth: draw vs {:016x} ps {:016x} {:?} | slice {} mip {} key {}x{}x{} {:?} | test {} write {} op {:?} bias {:?} cull {:?} front {:?} topology {:?} | viewport {} {} {} {} z [{}, {}] scissor {} {} {} {} | clamp {} rect {} | stencil {} {:?} {:?} clear {:?}",
                d.vs.0.hash,
                d.ps.as_ref().map_or(0, |x| x.0.hash),
                p.args,
                s.slice,
                s.mip,
                s.key.width,
                s.key.height,
                s.key.layers,
                s.key.format,
                y.z_test,
                y.z_write,
                y.z_op,
                y.bias,
                y.cull,
                y.front,
                y.topology,
                v.x,
                v.y,
                v.width,
                v.height,
                v.min_depth,
                v.max_depth,
                y.scissor.offset.x,
                y.scissor.offset.y,
                y.scissor.extent.width,
                y.scissor.extent.height,
                p.desc.depth_clamp,
                p.desc.rect,
                y.s_test,
                y.stencil[0],
                y.stencil[1],
                p.ds_clear
            );
        }
        let (vclasses, pclasses) = self.stage_classes(&d);
        // (The key's parts compared with the last draw's first: hashed for every draw they were ~2% of
        // the executor's thread in heavy views, run -025608, and a batch's draws share them.)
        let (vck, pck) = (class_key(&vclasses), class_key(&pclasses));
        let (vsp, psp) = (d.vs.0.id, d.ps.as_ref().map(|x| x.0.id));
        let mut key = match &self.last_gfx_key {
            Some((l, k)) if l.0 == vck && l.1 == pck && l.2 == vsp && l.3 == psp && l.4 == p.desc && l.5 == p.ps && l.6 == p.vs_wave64 && l.7 == p.base_instance => *k,
            _ => {
                let parts = (vck, pck, vsp, psp, p.desc, p.ps.clone(), p.vs_wave64, p.base_instance);
                let k = gfx_key_hash(&parts);
                self.last_gfx_key = Some((parts, k));
                k
            }
        };
        let (mut vclasses, mut pclasses) = (vclasses, pclasses);
        // (Step 2, `general_on`: a variant not made yet and not done on a worker, the pair's general
        // form used meanwhile (made here at its miss if new), the variant begun in the background
        // if no one began it, and taken at a later draw once done.)
        if !self.gfx.contains_key(&key) && prebuild_gfx_on() {
            if let Some((gkey, gv, gp)) = self.gfx_general_of(&d, &vclasses, &pclasses) {
                let k = PreKey::Gfx(key);
                let done = self.prebuild.as_ref().is_some_and(|x| x.done.0.lock().contains_key(&k));
                if !done {
                    if self.prebuild.is_none() && prebuild_on() {
                        self.prebuild = Some(Prebuild::start(self.ex.pipe_factory()));
                    }
                    let (vspec, pspec) = self.gfx_specs(&d, &vclasses, &pclasses);
                    if let Some(pb) = self.prebuild.as_mut() {
                        if !pb.inflight.contains(&k) && pb.begin(k, 3) {
                            let job = GfxJob { vs: d.vs.0, vspec, ps: d.ps.as_ref().map(|x| x.0).zip(pspec), desc: d.plan.desc };
                            let _ = pb.tx_prep.send((k, PreJob::Gfx(Box::new(job))));
                        }
                    }
                    if self.prebuild.is_some() {
                        key = gkey;
                        self.stats.dyn_uses[1] += gv.iter().chain(&gp).any(|&(r, _)| r == DYN_FORM) as u64;
                        (vclasses, pclasses) = (gv, gp);
                        self.stats.general_uses_gfx += 1;
                    }
                }
            }
        }
        if !self.gfx.contains_key(&key) {
            // (Its image classes kept for the programs' empty slots, `image_classes`.)
            // (The queued work's other missing pipelines started on the workers first.)
            self.miss_note(PreKey::Gfx(key));
            // (Kept for the preparation of later runs, `prep`.)
            super::prep::note(&super::prep::Variant::Gfx { vs: d.vs.0.id, ps: d.ps.as_ref().map(|x| x.0.id), vclasses: vclasses.clone(), pclasses: pclasses.clone(), desc: p.desc, ps_state: p.ps.clone(), vs_wave64: p.vs_wave64, base_instance: p.base_instance });
            let (vspec, pspec) = self.gfx_specs(&d, &vclasses, &pclasses);
            // (Built ahead on a worker, `Prebuild`: taken, or waited for while it is being built.)
            let pair = (d.vs.0.id, d.ps.as_ref().map_or(0, |x| x.0.id));
            let (began, seen) = self.prebuild.as_ref().map_or((None, false), |x| (x.began.get(&PreKey::Gfx(key)).copied(), x.seen_pairs.contains(&pair)));
            let pre = self.prebuild.as_mut().and_then(|x| x.take(&PreKey::Gfx(key))).and_then(|(o, w)| match o {
                PreOut::Gfx(r) => Some((r, w)),
                PreOut::Cs(_) | PreOut::Missing => None,
            });
            let what = || format!("vs {:016x} ps {:016x}", d.vs.0.hash, d.ps.as_ref().map_or(0, |x| x.0.hash));
            let inline = pre.is_none();
            let r = match pre {
                Some((r, waited)) => {
                    self.stats.gfx_prebuilt += 1;
                    self.stats.gfx_prebuild_wait += waited;
                    if waited >= Duration::from_millis(20) {
                        crate::info!("native exec: vs {:016x} ps {:016x}: its pipeline taken built ahead at flip {} (waited {:.1} ms for it)", d.vs.0.hash, d.ps.as_ref().map_or(0, |x| x.0.hash), self.flips, waited.as_secs_f64() * 1e3);
                    }
                    if waited >= Duration::from_micros(100) {
                        self.stats.gfx_waits += 1;
                        note_pipe_wait(&what(), waited, began, r.as_ref().map_or(Default::default(), |b| (b.made_in, b.translated_in, b.cpu_in)));
                    }
                    r.and_then(|b| self.ex.gfx_from(b))
                }
                None => self.ex.gfx_pipe(d.vs.0.hash, d.ps.as_ref().map_or(0, |x| x.0.hash), (&d.vs.0.insts, &d.vs.0.plan, &vspec), d.ps.as_ref().zip(pspec.as_ref()).map(|(x, s)| (&x.0.insts[..], &x.0.plan, s)), &p.desc),
            };
            let pipe = match r {
                Ok(g) => {
                    self.stats.gfx_pipes += 1;
                    self.stats.compile += g.made_in;
                    if inline {
                        self.stats.gfx_inline += g.made_in;
                        note_pipe_inline(&what(), g.made_in, g.translated_in, &self.unbegun_why(seen, "pair of stages"));
                    }
                    self.stats.translate += g.translated_in;
                    if g.heavy > 0 {
                        crate::warn!("native exec: alone mode: exact write-backs: vs {:016x} ps {:016x}: the marked modules have {} blocks (over {}): made unmarked, their stores written back by range", d.vs.0.hash, d.ps.as_ref().map_or(0, |x| x.0.hash), g.heavy, ::native::exec::MARKED_BLOCKS_MAX);
                    }
                    self.note_pipe(d.vs.0.hash, d.ps.as_ref().map_or(0, |x| x.0.hash), g.made_in, g.translated_in);
                    Some(g)
                }
                Err(e) => {
                    if self.stats.gfx_failed < 8 {
                        crate::warn!("native exec: vs {:016x} ps {:016x}: no graphics pipeline: {e}", d.vs.0.hash, d.ps.as_ref().map_or(0, |x| x.0.hash));
                    }
                    self.stats.gfx_failed += 1;
                    None
                }
            };
            self.gfx.insert(key, pipe);
        }
        if self.gfx.get(&key).is_none_or(|x| x.is_none()) {
            self.stats.draws_no_pipe += 1;
            return Ok(());
        }
        // (Alone mode: the ranges it writes, for the next effect's write-backs.)
        if alone() && !d.wb.is_empty() {
            wbc_note(&mut self.stats, self.ex.wbc_on, self.flips, d.vs.0.hash, &d.wb);
            let marked = self.gfx.get(&key).and_then(|x| x.as_ref()).is_some_and(|g| g.marked);
            let r = exact_split(&d.wb, marked);
            self.wb_pending.extend_from_slice(&r);
            if SYNC_UPS.load(Ordering::Relaxed) {
                for &(a, n) in &d.wb {
                    self.gpu_dirty.add(a >> 12, (a + n + PAGE - 1) >> 12);
                    self.dirty_gather.add(a >> 12, (a + n + PAGE - 1) >> 12);
                    if self.ex.lanes_active() {
                        self.dirty_by_lane[self.ex.cur_lane()].add(a >> 12, (a + n + PAGE - 1) >> 12);
                    }
                }
            }
        }
        // (A draw whose stages store ends the batch of draws it joins, `Exec::draw_writes`.)
        let writes = d.vs.0.plan.resources.iter().any(|r| r.written) || d.ps.as_ref().is_some_and(|x| x.0.plan.resources.iter().any(|r| r.written));
        let t_key = Tick::now();
        let mut vrec = d.vs.2.into_vec_in(std::mem::take(&mut self.rec_bufs[0]), grave_on().then_some(&mut self.grave));
        self.ex.place(d.vs.1, &d.vs.0.plan, &mut vrec)?;
        if !d.vs.0.layout.handles.is_empty() {
            self.img.prepare(&mut self.ex, &d.vs.0.layout, &vrec, d.vs.0.hash).map_err(|e| format!("vs {:016x}: its images: {e}", d.vs.0.hash))?;
        }
        let prec = match d.ps {
            Some((prog, w, rec)) => {
                let mut rec = rec.into_vec_in(std::mem::take(&mut self.rec_bufs[1]), grave_on().then_some(&mut self.grave));
                self.ex.place(w, &prog.plan, &mut rec)?;
                if !prog.layout.handles.is_empty() {
                    self.img.prepare(&mut self.ex, &prog.layout, &rec, prog.hash).map_err(|e| format!("ps {:016x}: its images: {e}", prog.hash))?;
                }
                Some((rec, prog.hash))
            }
            None => None,
        };
        let t_prep = Tick::now();
        // (A draw right after another with the same targets takes their views: looked up for every
        // draw they were ~3.2 ms of a heavy flip, run -033612. The depth target's feed is asked
        // every time: it follows what other work wrote.)
        let same = self.prev_draw && self.last_tgt.as_ref().is_some_and(|c| c.0 == p.colors && c.1 == p.depth);
        let (colors, depth) = if same {
            let c = self.last_tgt.as_ref().unwrap();
            (c.2, c.3)
        } else {
            let mut colors = [None; 8];
            for (n, c) in p.colors.iter().enumerate() {
                if let Some(s) = c {
                    colors[n] = Some(self.img.target_view(&mut self.ex, s).map_err(|e| format!("colour target {n}: {e}"))?);
                }
            }
            let depth = match &p.depth {
                Some((s, st)) => Some((self.img.target_view(&mut self.ex, s).map_err(|e| format!("depth target: {e}"))?, *st)),
                None => None,
            };
            self.last_tgt = Some((p.colors, p.depth, colors, depth));
            (colors, depth)
        };
        if let Some((s, _)) = &p.depth {
            self.img.feed_depth(&mut self.ex, &s.key).map_err(|e| format!("depth target's feed: {e}"))?;
            if !same {
                self.img.note_stencil(s.stencil, &s.key);
            }
        }
        let ds_clear = p.ds_clear.map(|(z, s, d, st)| {
            let mut a = ash::vk::ImageAspectFlags::empty();
            if z {
                a |= ash::vk::ImageAspectFlags::DEPTH;
            }
            if s {
                a |= ash::vk::ImageAspectFlags::STENCIL;
            }
            (a, d, st)
        });
        let targets = ::native::exec::Targets { colors, depth, extent: p.extent, ds_clear };
        // (An indirect draw's records as the executor's memory holds them: past 2^28 vertices in
        // all (count times instances over the records its count lets run) it is not the
        // console's work. In 4-2 a shadow draw (8c3e2137be9ee141) ran the executor's GPU until
        // its device was lost: left out and said, as such dispatches are.)
        if let (::native::exec::DrawArgs::Indirect { args, max, stride, count, .. }, true) = (p.args, guard_read()) {
            let n = (max as u64).min(4096);
            let len = ((n * stride as u64).min(1 << 16) as usize) & !3;
            let mut b = vec![0u8; len];
            let readable_args = len > 0 && self.ex.mirror.contains(args & !3, len as u64) && self.ex.read(args & !3, &mut b).is_ok();
            let mut cnt = [0u8; 4];
            let draws = match count {
                Some(c) if self.ex.mirror.contains(c & !3, 4) && self.ex.read(c & !3, &mut cnt).is_ok() => (u32::from_le_bytes(cnt) as u64).min(n),
                _ => n,
            };
            if readable_args {
                let w = |o: usize| b.get(o..o + 4).map_or(0u64, |x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]) as u64);
                let (mut total, mut worst) = (0u64, (0u64, 0u64));
                for k in 0..draws.min((len / (stride.max(4) as usize)) as u64) {
                    let o = (k * stride as u64) as usize;
                    let (verts, inst) = (w(o), w(o + 4));
                    if verts.saturating_mul(inst) > worst.0.saturating_mul(worst.1) {
                        worst = (verts, inst);
                    }
                    total = total.saturating_add(verts.saturating_mul(inst));
                }
                if total > 1 << 28 {
                    self.stats.huge_draws += 1;
                    if self.stats.huge_draws <= 16 {
                        // (Beside them, the first record in guest memory now (main's) and in the
                        // executor's, and the queues whose CP writes target it.)
                        let mine: Vec<String> = (0..5).map(|k| format!("{:08x}", w(4 * k))).collect();
                        let guest = if readable(args & !3, 20) { unsafe { std::slice::from_raw_parts((args & !3) as *const u32, 5) }.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ") } else { "unreadable".to_string() };
                        let cp = self.writers.get(&(args & !3)).map_or("none".to_string(), |q| format!("{q:x?}"));
                        let ws: Vec<String> = d.args_writers.iter().map(|w| format!("{w:016x}")).collect();
                        let wa: Vec<String> = d.args_after.iter().map(|w| format!("{w:016x}")).collect();
                        crate::warn!("native exec: draw vs {:016x} ps {:016x} at flip {}: its indirect records at {args:#x} hold {total} vertices in all in the executor's memory ({draws} records, the largest {} x {} instances; the first [{}], guest memory now [{guest}], CP writers {cp}, the page's writers in the frame before it [{}] and after it [{}], at the walk: {}): left out", d.vs.0.hash, prec.as_ref().map_or(0, |x| x.1), self.flips, worst.0, worst.1, mine.join(" "), ws.join(" "), wa.join(" "), d.args_note);
                    }
                    return Ok(());
                }
            }
        }
        let t_tgt = Tick::now();
        let pipe = self.gfx[&key].as_ref().unwrap();
        self.ex.when = d.cond;
        if let (Some(a), true) = (d.cond, cond_log_every() > 0) {
            self.cond_seen.entry(a).or_default().1 += 1;
        }
        {
            let (vs, q) = (d.vs.0.hash, self.cur_queue);
            let ps = prec.as_ref().map_or(0, |x| x.1);
            self.img.note_frame_op(|| format!("draw vs {vs:016x} ps {ps:016x} queue {q:#x}"));
        }
        let own_counts = (d.vs_own_loads.len(), d.ps_own_loads.len());
        self.ex.rec_loads = [std::mem::take(&mut d.vs_own_loads), std::mem::take(&mut d.ps_own_loads)];
        // (`DS_NATIVE_EXEC_STENCIL_PROBE=1` with a traced pixel program: its first draw a checked
        // frame clears a 64x64 corner of its stencil inside the rendering, and the stencil is read
        // after it.)
        let probe = stencil_probe_on() && prec.as_ref().is_some_and(|x| super::images::traced(x.1)) && !self.probed && p.depth.as_ref().is_some_and(|(_, st)| *st);
        self.ex.stencil_probe = probe;
        self.ex.draw_writes = writes;
        self.ex.draw_join = d.join;
        if indirect_log_flip() != 0 && self.flips == indirect_log_flip() {
            static LINES: AtomicU32 = AtomicU32::new(0);
            if let ::native::exec::DrawArgs::Indirect { args, max, stride, count, index } = p.args {
                if LINES.fetch_add(1, Ordering::Relaxed) < 400 {
                    let tg: Vec<String> = p.colors.iter().flatten().map(|s| format!("{:#x}", s.key.base)).chain(p.depth.iter().map(|(s, _)| format!("z{:#x}", s.key.base))).collect();
                    crate::info!("native exec: indirect draw at flip {}: records {args:#x} max {max} stride {stride} count {:?} index {:?}; targets [{}]; vs {:016x} ps {:016x}; writes {}; own loads {}+{}; cond {:?}", self.flips, count.map(|c| format!("{c:#x}")), index.map(|(i, t)| format!("{i:#x} {t:?}")), tg.join(" "), d.vs.0.hash, prec.as_ref().map_or(0, |x| x.1), d.wb.len(), own_counts.0, own_counts.1, d.cond);
                }
            }
        }
        let r = self.ex.draw(pipe, &vrec, prec.as_ref().map(|x| &x.0[..]), &targets, &p.dynamic, p.args);
        self.ex.checkpoint(prec.as_ref().map_or(d.vs.0.hash, |x| x.1), true);
        self.img.probe_after(&mut self.ex);
        let t_rec = Tick::now();
        self.stats.draw_parts[0] += t_key - t0;
        self.stats.draw_parts[1] += t_prep - t_key;
        self.stats.draw_parts[2] += t_tgt - t_prep;
        self.stats.draw_parts[3] += t_rec - t_tgt;
        self.ex.stencil_probe = false;
        self.ex.draw_writes = false;
        self.ex.draw_join = (false, None, None);
        self.ex.when = None;
        self.ex.rec_loads = [Vec::new(), Vec::new()];
        r?;
        if probe {
            self.probed = true;
            if let Some((s, _)) = p.depth.as_ref() {
                let k = self.img.resolved(&s.key);
                if let Some(img) = self.img.images.get(&k).map(|r| &r.n) {
                    let line = match self.ex.read_stencil(img, s.mip, s.slice) {
                        Ok(b) => {
                            let w = (k.width >> s.mip).max(1) as usize;
                            let corner = (0..64usize).flat_map(|y| (0..64usize).map(move |x| y * w + x)).filter(|&i| b.get(i) == Some(&0x5A)).count();
                            let mut hist = [0u64; 256];
                            for &x in &b {
                                hist[x as usize] += 1;
                            }
                            let mut top: Vec<(usize, u64)> = hist.iter().copied().enumerate().filter(|&(_, n)| n > 0).collect();
                            top.sort_by(|a, b| b.1.cmp(&a.1));
                            let t: Vec<String> = top.iter().take(6).map(|(v, n)| format!("{v:#x}: {n}")).collect();
                            format!("the corner's 4096 texels 0x5A at {corner}; the stencil after the draw: {}", t.join(", "))
                        }
                        Err(e) => format!("not read: {e}"),
                    };
                    crate::info!("native exec: stencil probe, ps {:016x}: {line}", prec.as_ref().map_or(0, |x| x.1));
                }
            }
        }
        let writer = prec.as_ref().map_or(d.vs.0.hash, |x| x.1);
        for s in p.colors.iter().flatten() {
            let k = self.img.resolved(&s.key);
            self.img.written.insert(k, writer);
        }
        if let Some((s, _)) = &p.depth {
            if p.dynamic.z_write || p.ds_clear.is_some() {
                let k = self.img.resolved(&s.key);
                self.img.written.insert(k, writer);
            }
        }
        self.rec_bufs[0] = vrec;
        if let Some((rec, _)) = prec {
            self.rec_bufs[1] = rec;
        }
        if self.grave.len() >= GRAVE_BATCH {
            self.grave_flush();
        }
        self.stats.draws += 1;
        self.stats.t_draws += t0.elapsed();
        Ok(())
    }

    /// The GPU profile's report (`gpu_profile_flip`): its time by kind of command and the programs
    /// that took the most.
    fn gpu_profile_report(&mut self) {
        let syncs = self.ex.gprof_syncs();
        let v = match self.ex.gprof_take() {
            Ok(v) => v,
            Err(e) => {
                crate::warn!("native exec: the GPU profile not read: {e}");
                return;
            }
        };
        let total: u64 = v.iter().map(|x| x.3).sum();
        let mut kinds = [(0u64, 0u64); ::native::exec::GK_NAMES.len()];
        let mut progs: HashMap<(u8, u64), (u64, u64)> = HashMap::new();
        // (The title's queues' dispatches and draws, and everything of theirs: what work of the
        // title's async compute queues could run beside the graphics queue's.)
        let mut queues: BTreeMap<u32, (u64, u64)> = BTreeMap::new();
        for &(k, _, _, ns, q) in &v {
            let e = queues.entry(q).or_default();
            e.1 += ns;
            if k == ::native::exec::GK_DISPATCH || k == ::native::exec::GK_DRAW {
                e.0 += ns;
            }
        }
        for &(k, h, _, ns, _) in &v {
            if let Some(e) = kinds.get_mut(k as usize) {
                e.0 += ns;
                e.1 += 1;
            }
            if h != 0 {
                let e = progs.entry((k, h)).or_default();
                e.0 += ns;
                e.1 += 1;
            }
        }
        // (Every mark in order, to the run folder: kind, program, groups, ns since the mark before.)
        if let Some(dir) = crate::run_dir() {
            let mut t = String::from("kind\tprogram\tgroups\tns\tqueue\n");
            for &(k, h, g, ns, q) in &v {
                t.push_str(&format!("{}\t{h:016x}\t{g}\t{ns}\t{q:#x}\n", ::native::exec::GK_NAMES[k as usize].split(' ').next().unwrap_or("?")));
            }
            let _ = std::fs::write(dir.join(format!("gpu-profile-{}.tsv", self.flips)), t);
            // (The title's label releases and waits among them: the marks before each.)
            let mut t = String::from("marks\tkind\tlabel\tqueue\n");
            for &(at, k, a, q) in &syncs {
                t.push_str(&format!("{at}\t{}\t{a:#x}\t{q:#x}\n", match k { 0 => "release", 1 => "wait", _ => "flip" }));
            }
            let _ = std::fs::write(dir.join(format!("gpu-syncs-{}.tsv", self.flips)), t);
        }
        let ks: Vec<String> = kinds.iter().enumerate().filter(|(_, e)| e.1 > 0).map(|(i, e)| format!("{} {:.2} ms ({})", ::native::exec::GK_NAMES[i], e.0 as f64 / 1e6, e.1)).collect();
        let mut top: Vec<((u8, u64), (u64, u64))> = progs.into_iter().collect();
        top.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        let ps: Vec<String> = top.iter().take(40).map(|((k, h), (ns, n))| format!("{} {h:016x} {:.2} ms ({n})", if *k == ::native::exec::GK_DRAW { "draw" } else { "dispatch" }, *ns as f64 / 1e6)).collect();
        let qs: Vec<String> = queues.iter().map(|(q, (w, a))| format!("{q:#x} {:.2} ms ({:.2} in all)", *w as f64 / 1e6, *a as f64 / 1e6)).collect();
        crate::info!("native exec: GPU profile of executor flip {}: {:.1} ms from its first command buffer's start to its last command ({} marks): {}; by the title's queue, its dispatches and draws: {}; the programs that took the most: {}", self.flips, total as f64 / 1e6, v.len(), ks.join(", "), qs.join(", "), ps.join(", "));
    }

    fn blocked_at(&self) -> String {
        let v: Vec<String> = self
            .queues
            .iter()
            .filter_map(|(q, ops)| match ops.front() {
                Some(Op::Wait { addr, reference, func, wide, mask, sub, epoch, .. }) => Some(format!("queue {q:#x} on {addr:#x} (function {func}, reference {reference:#x}, mask {mask:#x}, own value {:?}, guest {:?}, written by {:?}; the wait's submission {sub:x?}, flips met {epoch}; {} ops queued)", self.wait_value(*addr, *wide), guest_value(*addr, *wide), self.writers.get(addr), ops.len())),
                _ => None,
            })
            .collect();
        v.join(", ")
    }

    /// The queues whose first op is not a wait: that op's kind (the executor's stall reports).
    fn front_kinds(&self) -> String {
        let v: Vec<String> = self
            .queues
            .iter()
            .filter_map(|(q, ops)| {
                let k = match ops.front()? {
                    Op::Wait { .. } => return None,
                    Op::Upload(_) => "an upload",
                    Op::Dispatch(_) => "a dispatch",
                    Op::Write { .. } => "a CP write",
                    Op::Take(..) => "a take",
                    Op::Guest(_) => "a guest effect",
                    Op::Flip(..) => "a flip",
                    Op::Draw(_) => "a draw",
                    Op::End => "an end",
                    _ => "another op",
                };
                Some(format!("queue {q:#x} at {k} ({} ops queued, blocked {})", ops.len(), self.blocked.contains_key(q)))
            })
            .collect();
        if v.is_empty() { "none".to_string() } else { v.join(", ") }
    }

    /// The held check (main's queues idle, the title held): with `drained`
    /// every op the executor was given has run, else what is left is dropped
    /// (the translated renderer ran it); a compare check then sets every
    /// page the executor's work wrote since the last sync against guest
    /// memory; then every page it owns and every label it writes is synced
    /// from guest memory.
    /// The order report (`order`): traced dispatches each, draws into the
    /// traced depth surface as runs.
    /// One step of the depth bisection (`depth_bisect_on`) on this check's
    /// comparison of the traced depth surface.
    fn bisect_step(&mut self) {
        let texels = bisect_texels();
        let total = self.depth_draws;
        let [mut lo, mut hi, mut limit, mut found] = self.bisect;
        let Some((nearer, farther, zero, n)) = super::images::take_depth_measure() else {
            crate::info!("native exec: depth bisect: the traced depth surface was not compared ({total} draws into it)");
            return;
        };
        let shown = if limit == u64::MAX { "all".to_string() } else { format!("the first {limit}") };
        let mut line = format!("{shown} of {total} draws into the traced depth: the executor's nearer than main's at {nearer} texels, farther at {farther}, main's cleared at {zero} of {n}");
        if zero * 2 > n {
            line.push_str("; main's cleared: not counted");
        } else if found == 0 {
            let bad = nearer > texels;
            if limit == u64::MAX && total < 1000 {
                line.push_str("; too few draws for the scene: not counted");
            } else if limit == u64::MAX {
                if bad {
                    lo = 0;
                    hi = total;
                } else {
                    line.push_str("; nothing to find");
                    found = u64::MAX;
                }
            } else if bad {
                hi = limit;
            } else {
                lo = limit;
            }
            if found == 0 && hi > 0 {
                if hi - lo <= 1 {
                    found = hi;
                    limit = u64::MAX;
                    BISECT_TARGET.store(hi, Ordering::Relaxed);
                    line.push_str(&format!("; found: draw {hi} (traced in the next checked frame)"));
                } else {
                    limit = (lo + hi) / 2;
                }
            }
        }
        crate::info!("native exec: depth bisect: {line}; now low {lo}, high {hi}, the next limit {}", if limit == u64::MAX { "none".to_string() } else { limit.to_string() });
        self.bisect = [lo, hi, limit, found];
    }

    fn order_report(&mut self) {
        if self.order.is_empty() {
            return;
        }
        let mut out: Vec<String> = Vec::new();
        let mut run: Option<(u64, u64, u32, u64)> = None;
        for (seq, q, what) in std::mem::take(&mut self.order) {
            if what == "draw" {
                run = match run {
                    Some((a, _, rq, n)) if rq == q => Some((a, seq, rq, n + 1)),
                    Some((a, b, rq, n)) => {
                        out.push(format!("draws {a}..{b} on {rq:#x} ({n})"));
                        Some((seq, seq, q, 1))
                    }
                    None => Some((seq, seq, q, 1)),
                };
                continue;
            }
            if let Some((a, b, rq, n)) = run.take() {
                out.push(format!("draws {a}..{b} on {rq:#x} ({n})"));
            }
            out.push(format!("{seq} on {q:#x}: {what}"));
        }
        if let Some((a, b, rq, n)) = run {
            out.push(format!("draws {a}..{b} on {rq:#x} ({n})"));
        }
        crate::info!("native exec: the checked frame's order (traced dispatches, draws into the traced depth): {}", out.join("; "));
    }

    fn check(&mut self, c: CheckReq, drained: bool) -> CheckRep {
        if let Some(f) = self.lost {
            return CheckRep { text: format!("the executor's device was lost at flip {f}: nothing compared"), synced: false, dropped_pages: Vec::new(), sync_hashes: HashMap::new() };
        }
        self.order_report();
        let t0 = Instant::now();
        let mut dropped = 0u64;
        let mut dropped_pages: Vec<u64> = Vec::new();
        if !drained {
            // (What each queue left stood at: the wait it could not pass, its label as the
            // executor and guest memory hold it, who writes it; with every frame drawn, the
            // syncs dropped ~80,000-110,000 ops a time while a save loaded.)
            let mut stuck: Vec<String> = Vec::new();
            for (q, ops) in self.queues.iter().filter(|(_, v)| !v.is_empty()).take(8) {
                let front = match ops.front() {
                    Some(Op::Wait { addr, wide, func, reference, mask, epoch, walk, .. }) => format!(
                        "a wait on {addr:#x} func {func} ref {reference:#x} mask {mask:#x} (epoch {epoch}, the executor at flip {}): own {:x?}{}, walk {:x?}, guest now {:x?}, {}, its writers {:x?}, queued writes {}",
                        self.flips_in,
                        self.wait_value(*addr, *wide),
                        if self.is_fresh(*addr, *wide) { " (since the sync)" } else { "" },
                        walk,
                        guest_value(*addr, *wide),
                        if self.cross(*q, *addr, *wide) { "another queue's label" } else { "no other queue's" },
                        self.writers.get(addr),
                        self.pending_writes.get(addr).map_or(0, |s| s.len())
                    ),
                    Some(_) => "not a wait".to_string(),
                    None => continue,
                };
                stuck.push(format!("queue {q:#x}: {} ops, the first {front}", ops.len()));
            }
            if !stuck.is_empty() && self.stats.stuck_reports < 24 {
                self.stats.stuck_reports += 1;
                crate::info!("native exec: at the hold, queues not run to their end: {}", stuck.join("; "));
            }
            for v in self.seqs.values_mut() {
                v.clear();
            }
            self.pending_writes.clear();
            EXEC_FLIPS_DONE.fetch_add(self.queues.values().map(|q| flips_of(q.iter())).sum::<u64>(), Ordering::Relaxed);
            for q in self.queues.values_mut() {
                for o in q.drain(..) {
                    if let Op::Upload(v) = &o {
                        let bytes: u64 = v.iter().map(|i| i.1.len() as u64).sum();
                        QUEUED_BYTES.fetch_sub(bytes.min(QUEUED_BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
                        for (a, b) in v {
                            dropped_pages.extend((a >> 12)..((a + b.len() as u64) >> 12));
                        }
                    }
                    dropped += 1;
                }
            }
            self.blocked.clear();
        }
        if let Err(e) = self.ex.wait_idle() {
            return CheckRep { text: format!("not taken: {e}"), synced: false, dropped_pages, sync_hashes: HashMap::new() };
        }
        let names: HashMap<u8, String> = crate::engine::allocators().into_iter().map(|a| (a.id, a.name)).collect();
        // (Intervals as runs of at most 2048 pages: first page, pages.)
        let runs = |iv: &[(u64, u64)]| -> Vec<(u64, u64)> {
            let mut v: Vec<(u64, u64)> = Vec::new();
            for &(a, b) in iv {
                let mut x = a;
                while x < b {
                    let n = (b - x).min(2048);
                    v.push((x, n));
                    x += n;
                }
            }
            v
        };
        // A page's writers in walk order (consecutive repeats once) from the log.
        let writers_of = |p: u64| -> Vec<u64> {
            let mut v: Vec<u64> = Vec::new();
            for &(a, b, w) in &c.log {
                if a <= p && p < b && v.last() != Some(&w) {
                    v.push(w);
                }
            }
            v
        };
        let (mut equal, mut differ, mut unread, mut dwords, mut close, mut taint_equal, mut taint_differ) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut unchanged, mut permuted) = (0u64, 0u64);
        let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
        let mut by_writer: HashMap<u64, (u64, u64, String)> = HashMap::new();
        // Per writer: dwords within float tolerance, and its differing pages' dwords both ways.
        let mut writer_close: HashMap<u64, u64> = HashMap::new();
        let mut writer_words: HashMap<u64, (Vec<u32>, Vec<u32>)> = HashMap::new();
        let comparing = c.compare && drained;
        if comparing {
            doing("a check: comparing pages");
            for (p0, n) in runs(&c.written) {
                let (a, bytes) = (p0 << 12, n << 12);
                let mut mine = vec![0u8; bytes as usize];
                if self.ex.read(a, &mut mine).is_err() {
                    unread += n;
                    continue;
                }
                for k in 0..n {
                    let pa = a + (k << 12);
                    if !readable(pa, PAGE) {
                        unread += 1;
                        continue;
                    }
                    let p = pa >> 12;
                    let tainted = c.tainted.contains(p);
                    let g = unsafe { std::slice::from_raw_parts(pa as *const u8, PAGE as usize) };
                    let m = &mine[(k << 12) as usize..((k + 1) << 12) as usize];
                    if g == m {
                        if tainted {
                            taint_equal += 1;
                        } else {
                            equal += 1;
                        }
                        continue;
                    }
                    if tainted {
                        taint_differ += 1;
                        continue;
                    }
                    // (Not changed by the executor since the sync: bound writable, written by
                    // other work or the CPU.)
                    if c.synced.get(&p) == Some(&bytes_hash(m)) {
                        unchanged += 1;
                        continue;
                    }
                    // (The same dwords in another order: atomics' order.)
                    let mut sm: Vec<u32> = m.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
                    let mut sg: Vec<u32> = g.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
                    sm.sort_unstable();
                    sg.sort_unstable();
                    if sm == sg {
                        permuted += 1;
                        continue;
                    }
                    let d = ::native::check::compare(m, g);
                    differ += 1;
                    dwords += d.dwords as u64;
                    close += d.float_close as u64;
                    let class = names.get(&crate::engine::owner(pa)).cloned().filter(|n| !n.is_empty()).unwrap_or_else(|| format!("owner {}", crate::engine::owner(pa)));
                    *by_class.entry(class).or_insert(0) += 1;
                    let hist = writers_of(p);
                    let wr = hist.last().copied().unwrap_or(0);
                    *writer_close.entry(wr).or_insert(0) += d.float_close as u64;
                    let ww = writer_words.entry(wr).or_default();
                    if ww.0.len() < 4 << 20 {
                        ww.0.extend_from_slice(&sm);
                        ww.1.extend_from_slice(&sg);
                    }
                    let e = by_writer.entry(wr).or_insert((0, 0, String::new()));
                    e.0 += 1;
                    e.1 += d.dwords as u64;
                    if e.2.is_empty() {
                        let rd = |b: &[u8], i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                        if let Some(i) = (0..(PAGE / 4) as usize).find(|&i| rd(m, i) != rd(g, i)) {
                            let hist: Vec<String> = hist.iter().rev().take(4).rev().map(|h| if *h == 0 { "CP".to_string() } else { format!("{:08x}", h >> 32) }).collect();
                            e.2 = format!("{:#x}: native {:#x}, translated {:#x}, {} of the page's dwords differ, writers {}", pa + 4 * i as u64, rd(m, i), rd(g, i), d.dwords, hist.join(">"));
                        }
                    }
                }
            }
        }
        // The top differing writers' read-only inputs (their first dispatch in the frame): the
        // mirror's against guest memory's (equal when the executor read what the translated
        // renderer read, as far as nothing wrote them later in the frame).
        // (And the writers of the images that differ most: a draw's inputs by its pixel stage's
        // program, or its vertex stage's when it has none.)
        let (img_rep, img_writers) = if comparing {
            doing("a check: comparing images");
            let (r, w) = self.img.compare_written(&mut self.ex, &c.tainted_bases);
            (Some(r), w)
        } else {
            (None, Vec::new())
        };
        if comparing && depth_bisect_on() {
            self.bisect_step();
        }
        self.depth_draws = 0;
        let mut inputs_rep: Vec<String> = Vec::new();
        if comparing {
            let mut top: Vec<(u64, u64)> = by_writer.iter().map(|(h, v)| (*h, v.0)).filter(|(h, _)| *h != 0).collect();
            top.sort_by(|a, b| b.1.cmp(&a.1));
            let mut hs: Vec<u64> = top.into_iter().take(6).map(|(h, _)| h).collect();
            // (`DS_NATIVE_EXEC_CHECK_INPUTS=<hash>,...`: these programs' inputs compared too.)
            for h in check_inputs() {
                if let Some(&full) = c.inputs.keys().find(|k| **k == *h || **k >> 32 == *h) {
                    if !hs.contains(&full) {
                        hs.push(full);
                    }
                }
            }
            for h in img_writers {
                if !hs.contains(&h) {
                    hs.push(h);
                }
            }
            for h in hs {
                let Some((ranges, unr)) = c.inputs.get(&h) else {
                    inputs_rep.push(format!("{:08x}: no inputs kept", h >> 32));
                    continue;
                };
                let (mut pages, mut diff_pages, mut diff_dw, mut unread_pages) = (0u64, 0u64, 0u64, 0u64);
                let mut first = String::new();
                // (Of the differing pages: those the executor holds as its own (its work wrote them
                // in an earlier frame: the CPU's writes reach them only through the write watch at
                // the snapshots), and the first of the others (the walk uploads them by their
                // hashes).)
                let own_iv = &c.sync;
                let is_own = |pg: u64| {
                    let i = own_iv.partition_point(|&(s0, _)| s0 <= pg);
                    i > 0 && pg < own_iv[i - 1].1
                };
                let (mut diff_own, mut first_other) = (0u64, String::new());
                let mut own_detail: Vec<String> = Vec::new();
                for &(base, size) in ranges {
                    let (a0, a1) = (base & !(PAGE - 1), (base + size.max(1)).next_multiple_of(PAGE));
                    let mut mine = vec![0u8; (a1 - a0) as usize];
                    if self.ex.read(a0, &mut mine).is_err() {
                        continue;
                    }
                    for (k, m) in mine.chunks_exact(PAGE as usize).enumerate() {
                        let pa = a0 + k as u64 * PAGE;
                        pages += 1;
                        if !readable(pa, PAGE) {
                            unread_pages += 1;
                            continue;
                        }
                        let g = unsafe { std::slice::from_raw_parts(pa as *const u8, PAGE as usize) };
                        if g != m {
                            let d = ::native::check::compare(m, g);
                            diff_pages += 1;
                            diff_dw += d.dwords as u64;
                            if is_own(pa >> 12) {
                                diff_own += 1;
                                // (The first three: whether the write watch marks them now, and
                                // whether the last copy a snapshot took of them is as guest memory
                                // is now.)
                                if own_detail.len() < 3 {
                                    let pg = pa >> 12;
                                    let mut d = Vec::new();
                                    let marked = if super::ww::peek(pg, pg + 1, &mut d) { if d.is_empty() { "unmarked" } else { "marked" } } else { "unknown" };
                                    let last = OWN_LAST.lock().as_ref().and_then(|m| m.get(&pg).map(|e| e.0));
                                    let now = page_hash(pa);
                                    let lastw = match last {
                                        None => "never taken",
                                        Some(h) if h == now => "last taken as it is now",
                                        Some(_) => "last taken otherwise",
                                    };
                                    own_detail.push(format!("{pa:#x} {marked}, {lastw}, {} dwords", d.len().max(0) + ::native::check::compare(m, g).dwords as usize - d.len()));
                                }
                            } else if first_other.is_empty() {
                                let rd = |b: &[u8], i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                                if let Some(i) = (0..(PAGE / 4) as usize).find(|&i| rd(m, i) != rd(g, i)) {
                                    let o = crate::engine::owner(pa);
                                    first_other = format!("; the first not its own at {:#x}: native {:#x}, guest {:#x}, {}, {} dwords of the page", pa + 4 * i as u64, rd(m, i), rd(g, i), names.get(&o).cloned().unwrap_or_else(|| format!("owner {o}")), d.dwords);
                                }
                            }
                            if first.is_empty() {
                                let rd = |b: &[u8], i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                                if let Some(i) = (0..(PAGE / 4) as usize).find(|&i| rd(m, i) != rd(g, i)) {
                                    let o = crate::engine::owner(pa);
                                    first = format!(" (the first at {:#x}: native {:#x}, guest {:#x}, {})", pa + 4 * i as u64, rd(m, i), rd(g, i), names.get(&o).cloned().unwrap_or_else(|| format!("owner {o}")));
                                }
                            }
                        }
                    }
                }
                let od = if own_detail.is_empty() { String::new() } else { format!("; own ones: {}", own_detail.join(", ")) };
                inputs_rep.push(format!("{:08x}: {} ranges, {pages} pages: {diff_pages} differ ({diff_dw} dwords; {diff_own} of them the executor's own){first}{first_other}{od}, {unread_pages} unreadable now, {unr} unreadable at the walk", h >> 32, ranges.len()));
            }
        }
        let cmp_ms = t0.elapsed().as_secs_f64() * 1e3;
        // Every own page synced from guest memory, and every label the executor's CP writes.
        // (Guest memory copied first and the copy both hashed and uploaded: the title's threads
        // go on writing while it is held, and the title side's hash taken after the reply named
        // bytes the mirror never got, a page then left stale while it stayed so. In 4-2 an
        // indirect draw's records, written by the CPU, were older colour data in the mirror.)
        let mut synced = 0u64;
        let mut sync_hashes: HashMap<u64, u64> = HashMap::new();
        let mut snap: Vec<u8> = Vec::new();
        let mut pieces: Vec<(u64, u64)> = Vec::new();
        doing("a check: syncing own pages");
        for (p0, n) in runs(&c.sync) {
            pieces.clear();
            let a = p0 << 12;
            if readable(a, n << 12) {
                let mut k = 0;
                while k < n {
                    let m = (n - k).min(4096);
                    pieces.push((a + (k << 12), m));
                    k += m;
                }
            } else {
                pieces.extend((0..n).map(|k| a + (k << 12)).filter(|&pa| readable(pa, PAGE)).map(|pa| (pa, 1)));
            }
            for &(pa, m) in &pieces {
                snap.clear();
                snap.extend_from_slice(unsafe { std::slice::from_raw_parts(pa as *const u8, (m << 12) as usize) });
                if self.ex.upload_many(&[(pa, &snap[..])]).is_ok() {
                    synced += m;
                    for (k, pg) in snap.chunks_exact(PAGE as usize).enumerate() {
                        sync_hashes.insert((pa >> 12) + k as u64, bytes_hash(pg));
                    }
                }
            }
            if self.ex.wait_idle().is_err() {
                break;
            }
        }
        let _ = self.ex.wait_idle();
        // Every image from main's cache (render targets and storage images never reach guest
        // memory; textures are detiled there already).
        // (At a check the next sync fills them again before the next checked frame.)
        let ti = Instant::now();
        let (img_synced, img_bytes, img_failed) = if c.compare && !continuous() {
            self.img.written.clear();
            (0, 0, 0)
        } else {
            // (Every frame drawn: every image kept and filled again. Only those used since the
            // last hold were, the others made again blank at their next use (filled at the next
            // hold): a check one flip after a sync kept one frame's images, and the intro's movie
            // went a flat grey 10-30 flips later, 2026-11-28.)
            if continuous() || std::env::var("DS_NATIVE_EXEC_KEEP_IMAGES").ok().as_deref() == Some("1") {
                doing("a check: syncing images");
                if check_no_image_sync() {
                    (0, 0, 0)
                } else {
                    self.img.sync_all(&mut self.ex)
                }
            } else {
                self.img.release_unused(&mut self.ex)
            }
        };
        let img_ms = ti.elapsed().as_secs_f64() * 1e3;
        let mut labels = 0u64;
        let addrs: Vec<u64> = self.writers.keys().copied().collect();
        for a in addrs {
            if let Some(v) = guest_value(a, false) {
                self.labels.insert(a, v as u32);
                labels += 1;
            }
        }
        self.fresh.clear();
        self.guest_too.clear();
        let s = &self.stats;
        let mut cls: Vec<(String, u64)> = by_class.into_iter().collect();
        cls.sort_by(|a, b| b.1.cmp(&a.1));
        let mut wrs: Vec<(u64, (u64, u64, String))> = by_writer.into_iter().collect();
        wrs.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        // (A writer whose differing pages hold the same dwords both ways, across pages: an
        // order of atomics or appends.)
        let permuted_writers: HashSet<u64> = writer_words
            .into_iter()
            .filter_map(|(h, (mut a, mut b))| {
                a.sort_unstable();
                b.sort_unstable();
                (a == b).then_some(h)
            })
            .collect();
        let head = if comparing {
            format!(
                "{} pages the executor's work wrote in the frame: {equal} equal, {differ} differ ({dwords} dwords, {close} of them within float tolerance), {permuted} the same dwords in another order, {unchanged} not changed by the executor since the sync, {unread} unread; of those that read what left-out work wrote, {taint_equal} equal and {taint_differ} differ; differing by allocator: {}; by last writer (pages, dwords, the first): {}",
                c.written.iter().map(|&(a, b)| b - a).sum::<u64>(),
                if cls.is_empty() { "none".to_string() } else { cls.iter().take(6).map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ") },
                if wrs.is_empty() { "none".to_string() } else { wrs.iter().take(8).map(|(h, (n, d, ex))| format!("{} {n} {d}, {} within float tolerance{} ({ex})", if *h == 0 { "the CP".to_string() } else { format!("{h:016x}") }, writer_close.get(h).copied().unwrap_or(0), if permuted_writers.contains(h) { ", a permutation across its pages" } else { "" })).collect::<Vec<_>>().join("; ") }
            ) + &if inputs_rep.is_empty() { String::new() } else { format!("; their first dispatch's read-only inputs, mirror against guest memory: {}", inputs_rep.join("; ")) }
        } else if c.compare {
            format!("not compared: the executor had not run {dropped} ops at the hold ({})", self.blocked_at())
        } else if drained {
            "synced".to_string()
        } else {
            format!("synced, {dropped} ops it had not run dropped ({} pages of uploads among them)", dropped_pages.len())
        };
        let x = self.ex.stats;
        let head = match img_rep {
            Some(r) => format!("{head}; {r}"),
            None => head,
        };
        let text = format!(
            "{head}; {cmp_ms:.0} ms, {synced} own pages and {labels} labels synced, {img_synced} images from main's cache ({} MiB, {img_ms:.0} ms; {img_failed} not: {}); images: {}; {} dispatches left out for their views; {} draws ({} graphics pipelines, {} failed, {} draws without one, {:.1} us a draw; {} dispatches and draws under a COND_EXEC's word; {} record words loaded from the mirror, memory its own work writes; fast clears {} applied, {} with no image yet, {} unread, {} not one code, {} not interpreted; images zero-filled {}, covered with other data {}, with no span known {}); its thread a dispatch: placing {:.2} us, views {:.2} us, recording {:.2} us; uploads {:.2} us an op ({} ops), other ops {:.0} ms in all; the executor so far: {} dispatches ({} without a pipeline), {} pipelines made ({:.0} ms), {} errors, {} indirect dispatches left out for a group count past 2^24 ({} traced ones unlike guest memory's), {} indirect draws left out past 2^28 vertices, {} indirect commands through the guard pass ({} dispatches and {} draw records zeroed), {} forced waits, {} waits passed on guest memory, {} ops queued at most ({} stops with its queues full), {:.0} ms busy, {:.0} ms idle, {:.0} ms with work no queue could run (waits begun: {} on another queue's label, {} on a CPU label before a later flip, {} on a CPU label not yet set), {:.0} ms in submissions ({} sparse binds, {:.0} ms), {:.0} ms waiting for the GPU, {} GPU submissions, {} MiB uploaded, {} MiB of the mirror bound",
            img_bytes >> 20,
            self.img.stats.sync_failed,
            self.img.line(),
            s.no_views,
            s.draws,
            s.gfx_pipes,
            s.gfx_failed,
            s.draws_no_pipe,
            s.t_draws.as_secs_f64() * 1e6 / s.draws.max(1) as f64,
            x.conditional,
            x.ring_loads,
            s.fc_applied,
            s.fc_no_image,
            s.fc_unread,
            s.fc_mixed,
            s.fc_other,
            s.fill_clears,
            s.fill_not_zero,
            s.fill_no_span,
            s.t_place.as_secs_f64() * 1e6 / s.dispatches.max(1) as f64,
            s.t_views.as_secs_f64() * 1e6 / s.dispatches.max(1) as f64,
            s.t_record.as_secs_f64() * 1e6 / s.dispatches.max(1) as f64,
            s.t_upload.as_secs_f64() * 1e6 / s.upload_ops.max(1) as f64,
            s.upload_ops,
            s.t_other.as_secs_f64() * 1e3,
            s.dispatches,
            s.no_pipe,
            s.pipes,
            s.compile.as_secs_f64() * 1e3,
            s.errors,
            s.huge_groups,
            s.args_unlike,
            s.huge_draws,
            x.guarded,
            self.ex.guard_counts()[0],
            self.ex.guard_counts()[1],
            s.forced,
            s.guest_passes,
            s.lag_max,
            s.full_stops,
            s.busy.as_secs_f64() * 1e3,
            s.idle.as_secs_f64() * 1e3,
            s.blocked.as_secs_f64() * 1e3,
            s.waits_cross,
            s.waits_flip,
            s.waits_cpu,
            x.flush_ns as f64 / 1e6,
            x.binds,
            x.bind_ns as f64 / 1e6,
            x.wait_ns as f64 / 1e6,
            x.submits,
            x.upload_bytes >> 20,
            (self.ex.mirror.pages * self.ex.mirror.page) >> 20
        );
        if continuous() && s.snaps_applied + s.snaps_missed > 0 {
            crate::info!(
                "native exec: wait snapshots, every frame drawn: {} applied, {} missed, {} MiB uploaded from them, {} KiB of uploads and {} record words patched, {:.0} ms waited for them",
                s.snaps_applied,
                s.snaps_missed,
                s.snap_bytes >> 20,
                s.snap_patched >> 10,
                s.snap_words,
                s.snap_wait.as_secs_f64() * 1e3
            );
        }
        CheckRep { text, synced: true, dropped_pages, sync_hashes }
    }
}

fn run(rx: Receiver<Msg>) {
    // The native device only after the translated renderer's (livecheck.rs); on its own there is
    // none (NATIVE-DESIGN.md 7o).
    let t0 = Instant::now();
    while !super::own() && crate::gpu::vk::try_ctx().is_none() && t0.elapsed() < Duration::from_secs(120) {
        std::thread::sleep(Duration::from_millis(50));
    }
    // (The pipeline store's device: the driver's own cache off for it where the driver lets it
    // be, the store holding what it would, NATIVE-DESIGN.md 9 step 3.)
    if crate::paths().root.is_some() {
        ::native::store::set_device_for_store();
    }
    let ex = match ::native::gpu::Gpu::new().and_then(|mut g| {
        crate::info!("native exec: the Vulkan devices: {}; the executor's: {}", g.devices, g.name);
        // (Its pipelines kept in the checkout's local-data, never a player's folder: a new area's
        // first checked frame made ~125 of them in 136 s after a driver update.)
        if crate::paths().root.is_some() {
            // (A file over `DS_NATIVE_PCACHE_MAX_MIB`, 512 by default, not read: the cache started
            // empty and the file replaced by this run's pipelines at its first save. At 2.06 GB it was
            // read whole at the start and held whole at every save, eight a boot, 2 GB each time at
            // the level load's memory peak, NATIVE-FINDINGS.md 2026-12-03 evening.)
            let cap = std::env::var("DS_NATIVE_PCACHE_MAX_MIB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(512) << 20;
            // (`DS_NATIVE_COLD=1`, a test: no file, every pipeline compiled, `gpu::cold`.)
            // (`DS_NATIVE_PCACHE=0`, a test: no file, the modules as usual, so the driver's own
            // cache alone serves what it holds.)
            // (The pipeline store, NATIVE-DESIGN.md 9 step 3: a file a pipeline, made from it when
            // needed, in the single cache file's place. `DS_NATIVE_STORE=0`: the file instead.)
            let store_dir = super::native_cache().join("native-store");
            let stored = ::native::store::device_for_store() && g.open_store(store_dir.clone(), ::native::store::budget());
            crate::info!("native exec: graphics pipelines by stage (NATIVE-DESIGN.md 9 step 4): {} (the device: {}); the address book (a lost device's faulting addresses named): {}", if g.gfx_libs.is_some() && ::native::exec::gpl_in_play() { "on" } else if g.gfx_libs.is_some() { "off (DS_NATIVE_GPL=0)" } else { "off" }, g.gpl_said, if g.book_on() { "on" } else if ::native::addrbook::on() { "off (the driver reports no bindings)" } else { "off (DS_NATIVE_ADDRESS_BOOK=0)" });
            if ::native::store::device_for_store() {
                crate::info!(
                    "native exec: the pipeline store {} ({}); the driver's own cache {} (pipeline binaries: {}); the driver asked whether a pipeline's data makes it: {}",
                    if stored { "opened" } else { "NOT opened" },
                    store_dir.display(),
                    if g.pbin_internal_off { "off for the device" } else { "on" },
                    g.pbin_said,
                    g.cache_control
                );
            }
            let (n, over) = if ::native::gpu::cold().is_some() {
                crate::info!("native exec: DS_NATIVE_COLD: every module unique to this boot, so every pipeline is compiled; the pipeline cache's file neither read nor written");
                (0, false)
            } else if stored {
                (0, false)
            } else if std::env::var("DS_NATIVE_PCACHE").ok().as_deref() == Some("0") {
                crate::info!("native exec: DS_NATIVE_PCACHE=0: the pipeline cache's file neither read nor written");
                (0, false)
            } else {
                g.load_pipeline_cache_capped(super::native_cache().join("native-pipelines.bin"), cap)
            };
            if over {
                crate::info!("native exec: the pipeline cache's file is over {} MiB: not read, the cache starts empty and its first save replaces the file", cap >> 20);
            }
            // (Translated modules kept across runs, NATIVE-DESIGN.md 8.)
            if let Some(l) = ::native::exec::trcache::open(super::native_cache().join("native-translations")) {
                crate::info!("native exec: translations {l}");
            }
            // (Programs and pipeline variants kept for the preparation, NATIVE-DESIGN.md 8.1.)
            if alone() && prebuild_on() {
                super::prep::open(super::native_cache());
            }
            crate::info!("native exec: the pipeline cache: {n} bytes read");
        }
        Exec::new(g, SPAN_BASE, SPAN_END - SPAN_BASE)
    }) {
        Ok(x) => x,
        Err(e) => {
            crate::error!("native exec: no native executor: {e}");
            EXEC_READY.store(true, Ordering::Release);
            return;
        }
    };
    crate::info!("native exec: the records' ring in {}; compute modules declare maximal reconvergence: {}", ex.ring_place(), ex.gpu.max_reconv);
    // (The hitch census: the executor's waits for its GPU noted, NATIVE-DESIGN.md 9 step 1.)
    let _ = ::native::exec::HITCH_GPU_WAIT.set(|t0, what| crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::GpuWait, t0, || what.to_string()));
    let _ = ::native::exec::HITCH_HOST_WAIT.set(|t0, what| crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Upload, t0, || what.to_string()));
    let _ = NATIVE_BUDGET.set(ex.gpu.budget());
    let mut ex = ex;
    ex.serial = std::env::var("DS_NATIVE_EXEC_BARRIERS").ok().as_deref() == Some("all");
    ex.serial_dispatches = std::env::var("DS_NATIVE_EXEC_BARRIERS").ok().as_deref() == Some("dispatches");
    ex.light_uploads = std::env::var("DS_NATIVE_EXEC_LIGHT_UPLOADS").ok().as_deref() != Some("0");
    // (Every frame drawn: main logs the bases whose texels it changes, for the refills; not with
    // native textures, which take nothing from main's cache.)
    if continuous() && !super::tex::on() {
        crate::gpu::images::content_changes_on();
    }
    crate::info!("native exec: the executor on {} (mirror of {} GiB, sparse pages of {} KiB; barriers {})", ex.gpu.name, (SPAN_END - SPAN_BASE) >> 30, ex.mirror.page >> 10, if ex.serial { "after every dispatch" } else { "at the title's ordering points" });
    // (Alone mode's exact write-backs: the written-bit map, then the modules mark their stores.)
    // (Opt-in while the gathers are made coarser: one at every effect held the boot to ~1 flip in
    // 1.4 s, run -150849, NATIVE-FINDINGS.md.)
    if alone() && alone_default("DS_NATIVE_ALONE_EXACT") {
        // (Every page wanted, `DS_NATIVE_ALONE_EXACT_ALL`: a ring four times as large, ~277 MiB;
        // 16,384 records dropped 260,622 pages in the title's first 254 gathers, run -171219.)
        // (`=later`: the large ring for `native coherent`.)
        // (With imports the gather stores most pages straight into guest memory: the ring as usual.)
        let all = (matches!(std::env::var("DS_NATIVE_ALONE_EXACT_ALL").ok().as_deref(), Some("1") | Some("later")) || alone_default("DS_NATIVE_ALONE_COHERENT")) && !alone_default("DS_NATIVE_ALONE_IMPORTS");
        // (`DS_NATIVE_WB_RING=<records>`, a test: the ring's size, rounded up to a power of two.)
        let ring = std::env::var("DS_NATIVE_WB_RING").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(if all { 2 * ::native::exec::WB_RING_RECORDS } else { ::native::exec::WB_RING_RECORDS });
        if ring != ::native::exec::WB_RING_RECORDS {
            crate::info!("native exec: alone mode: the write-backs' gather ring of {} records (DS_NATIVE_WB_RING)", ring.max(1024).next_power_of_two());
        }
        match ex.enable_marks(ring, MARKS_BASE) {
            Ok(()) => {
                ::native::record::MARKS_BASE.store(MARKS_BASE, Ordering::Relaxed);
                if let Some(g) = ex.wbg.as_ref() {
                    WANTED.store(g.wanted.ptr as usize, Ordering::Relaxed);
                }
                EXACT_ON.store(true, Ordering::Relaxed);
                crate::info!("native exec: alone mode: the write-backs' gather ring in {} host memory", if ::native::exec::WB_RING_CACHED.load(Ordering::Relaxed) { "cached" } else { "uncached (write-combined)" });
                if exact_all() {
                    if let Some(g) = ex.wbg.as_ref() {
                        let bytes = (rdna::kernels::MARK_SPAN_BYTES / 4096 / 8) as usize;
                        unsafe { std::ptr::write_bytes(g.wanted.ptr, 0xFF, bytes) };
                    }
                    crate::info!("native exec: alone mode: exact write-backs of every page of the window (`DS_NATIVE_ALONE_EXACT_ALL`)");
                }
                crate::info!("native exec: alone mode: exact write-backs: the written-bit map over [{MARKS_BASE:#x}, +{} GiB) made", rdna::kernels::MARK_SPAN_BYTES >> 30);
            }
            Err(e) => crate::warn!("native exec: alone mode: no written-bit map ({e}): ranges written back as before"),
        }
    }
    let mut r = Run { miss_scanned: BTreeMap::new(), wb_pending: Vec::new(), alone_ends: HashMap::new(), gather_due: false, held: Vec::new(), gpu_dirty: Pages::default(), dirty_gather: Pages::default(), gather_pending: VecDeque::new(), pending_union: Pages::default(), dirty_by_lane: Default::default(), gath_lanes: VecDeque::new(), dma_dirty: Pages::default(), imports: None, known: Vec::new(), look_floor: 0, label_due: Default::default(), pending_labels: BTreeMap::new(), label_rel: Default::default(), win_copy: Default::default(), gath_flip: Pages::default(), copied_at: Vec::new(), landed_at: Vec::new(), landed_pg: Vec::new(), ranges_pending: VecDeque::new(), ab_phase: (0, 0, 0, Duration::ZERO), chunk_t: None, batchable: Default::default(), streak: ((0, false, [0; 3], 0, 0), 0), prebuild: None, code_progs: HashMap::new(), cond_seen: HashMap::new(), probed: false, depth_draws: 0, bisect: [0, 0, u64::MAX, 0], seqs: BTreeMap::new(), next_seq: 0, order: Vec::new(), seq: 0, cur_queue: 0, ex, queues: BTreeMap::new(), labels: Default::default(), writers: HashMap::new(), guest_too: HashSet::new(), pipes: Default::default(), img: super::images::Reg::default(), gfx: Default::default(), null_checked: Default::default(), last_gfx_key: None, last_tgt: None, prev_draw: false, rec_bufs: Default::default(), op_n: 0, member_tpl: None, grave: Vec::new(), grave_tx: None, blocked: HashMap::new(), flips: 0, flips_in: 0, cpu_labels: HashSet::new(), lost: None, timed_out: false, watch_last: None, watch_lines: 0, fresh: Default::default(), last_wait: HashMap::new(), pending_writes: Default::default(), stats: XStats::default(), drain_note: None, share_form: 0, share_n: 0, share_slots: [0; ::native::exec::SHARE_SLOTS], share_skipped: 0, sample_after: 0, cur_snap: HashMap::new(), holds: 0, last_rep: None, fill_decisions: HashMap::new(), clear_decisions: HashMap::new(), probe_checks: Vec::new(), frame_values: VecDeque::new(), win_level: Vec::new(), arm_faults_seen: 0, arm_pause_until: 0, disarm_q: Vec::new(), arm_targets: [false; 256], arm_rounds: 0, arm_was_on: false, arm_cpu_was: false, private_ids: [false; 256], private_ids_at: 0, private_mibs: Vec::new(), private_armed: Vec::new(), clear_ranges: HashMap::new(), clear_gpu_ids: [false; 256], clear_reads_seen: 0, clear_draws_at: 0, clear_play: 0, clear_light: 0, clear_open: false };
    // (The pipelines kept from earlier runs started on the prebuild workers, NATIVE-DESIGN.md 8.1;
    // not with the translator's probe, whose spec they lack.)
    if alone() && prebuild_on() && super::prep::on() && probe_spec().is_none() {
        r.start_prep();
    }
    // (Alone mode's guest memory imported on demand, `DS_NATIVE_ALONE_IMPORTS=1` with exact
    // write-backs: the fast form of the coherence model, NATIVE-DESIGN.md 7k.)
    if exact_wb() && alone_default("DS_NATIVE_ALONE_IMPORTS") && r.ex.gpu.ext_host.is_some() {
        if let (Some(g), Some(imp)) = (r.ex.wbg.as_ref(), r.ex.gpu.host_importer()) {
            r.imports = Some(super::imports::Imports::new(g.table.ptr, MARKS_BASE, rdna::kernels::MARK_SPAN_BYTES, imp));
            crate::info!("native exec: alone mode: guest memory imported on demand (alignment {:#x})", r.ex.gpu.import_align);
        }
    }
    // (`DS_NATIVE_ALONE_COHERENT=1`: the whole coherence model from the start, as `native
    // coherent` switches it on mid-run.)
    if exact_wb() && alone_default("DS_NATIVE_ALONE_COHERENT") {
        request_coherent();
    }
    EXEC_READY.store(true, Ordering::Release);
    let mut check: Option<Box<CheckReq>> = None;
    // (A stall said: every queue with work blocked 300 ms or more, reported once until a step runs.)
    let mut stall_said = false;
    // (Every frame drawn: the memory watched twice a second on a thread of its own, a step
    // of the executor's running for seconds at times.)
    if continuous() {
        let _ = std::thread::Builder::new().name("native-exec-memory".into()).spawn(|| {
            let mut gov = WsGov::new();
            let mut tc = ThreadCensus::default();
            let mut good_since: Option<Instant> = None;
            let mut stuck_said: u64 = 0;
            let mut ticks = 0u64;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                if EXEC_STOP.load(Ordering::Relaxed) {
                    return;
                }
                let Some((phys, commit)) = avail_mib() else { continue };
                ticks += 1;
                if let Some(g) = gov.as_mut() {
                    g.tick(phys);
                }
                let budget = device_budget();
                // (Alone mode: short of commit, the executor's video memory given back sooner
                // instead of sitting out frames: it is the title's only GPU, and the submissions
                // dropped while it sat out never wrote the labels the title waits on, which froze
                // the game for good, run -213859. The commit fell 6.3 GB as its video memory did.)
                let commit_short = alone() && commit < LOW_COMMIT_MIB;
                let vram_hot = commit_short || budget.is_some_and(|(u, b)| b > 0 && u * 100 > b * pressure_vram_pct());
                let hot = vram_hot || phys < PRESSURE_MEMORY_MIB;
                VRAM_PRESSURE.store(vram_hot, Ordering::Relaxed);
                let holes = EXEC_SLAB_FREE.load(Ordering::Relaxed);
                VRAM_ROOMY.store(budget.is_some_and(|(u, b)| b > 0 && u.saturating_sub(holes) * 100 < b * room_vram_pct()), Ordering::Relaxed);
                // (Every change logged: on even ticks only, the level load's spells went unseen in
                // half the boots, NATIVE-FINDINGS 2026-12-03.)
                if hot != MEM_PRESSURE.swap(hot, Ordering::Relaxed) {
                    crate::info!("native exec: memory pressure {} ({phys} MiB free, {commit} MiB of commit, video memory {} MiB of budget {} MiB)", if !hot { "off" } else if vram_hot || !super::tex::on() { "on: textures unused for 30 flips given back" } else { "on: the mirror's pages given back sooner (textures as before: video memory has room)" }, budget.map_or(0, |b| b.0 >> 20), budget.map_or(0, |b| b.1 >> 20));
                }
                if ticks % 20 == 0 {
                    crate::info!("native exec: memory: {}", memory_line(phys, commit));
                    if let Some(c) = tc.take() {
                        crate::info!("native exec: CPU by thread {c}");
                    }
                    if ws_census_on() {
                        crate::info!("native exec: the working set: {}", ws_census());
                        crate::info!("native exec: the commit: {}", commit_census());
                    }
                }
                {
                    let (what, since, n) = *EXEC_DOING.lock();
                    if let Some(t) = since.filter(|t| t.elapsed() >= Duration::from_secs(10)) {
                        let t: Tick = t;
                        if stuck_said != n {
                            stuck_said = n;
                            let (prog, phase) = (CUR_PIPE_PROG.load(Ordering::Relaxed), ::native::exec::PIPE_PHASE.load(Ordering::Relaxed));
                            crate::warn!("native exec: the executor's thread has been at \"{what}\" for {:.1} s (the last pipeline begun: {prog:016x}, phase {phase} (1 translating, 2 the driver))", t.elapsed().as_secs_f64());
                            // (In the driver: its modules saved to the run folder, local data.)
                            if phase == 2 {
                                if let (Some(dir), Ok(m)) = (crate::run_dir(), ::native::exec::PIPE_MODULES.lock()) {
                                    for (i, words) in m.iter().enumerate() {
                                        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                                        let p = dir.join(format!("stuck-{prog:016x}-{i}.spv"));
                                        if std::fs::write(&p, &bytes).is_ok() {
                                            crate::warn!("native exec: the module the driver is at saved: {} ({} bytes)", p.display(), bytes.len());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if alone() {
                    // (Never sits out frames: `commit_short` above.)
                } else if !EXEC_PAUSED.load(Ordering::Relaxed) {
                    if (phys < low_memory_mib().0 && gov.is_none()) || commit < LOW_COMMIT_MIB {
                        crate::warn!("native exec: {}: the every-frame executor sits out frames until there is more", memory_line(phys, commit));
                        EXEC_PAUSED.store(true, Ordering::Relaxed);
                        good_since = None;
                    }
                } else if (phys >= low_memory_mib().1 || gov.is_some()) && commit >= RESUME_COMMIT_MIB {
                    let since = *good_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= RESUME_AFTER {
                        crate::info!("native exec: {phys} MiB of memory and {commit} MiB of commit available: the every-frame executor rejoins at the next sync");
                        EXEC_PAUSED.store(false, Ordering::Relaxed);
                        good_since = None;
                    }
                } else {
                    good_since = None;
                }
            }
        });
    }
    loop {
        if EXEC_STOP.load(Ordering::Relaxed) {
            let queued: usize = r.queues.values().map(|q| q.len()).sum();
            crate::warn!("native exec: the executor stopped ({queued} ops queued dropped)");
            super::present::clear_probe();
            super::present::own_detach();
            r.queues.clear();
            r.seqs.clear();
            r.pending_writes.clear();
            return;
        }
        if !EXEC_PAUSED.load(Ordering::Relaxed) {
            r.stats.released_for_pause = false;
        }
        if EXEC_PAUSED.load(Ordering::Relaxed) && !r.stats.released_for_pause {
            // (Sitting out frames for memory: the snapshots held and its images given back, ~0.6
            // GiB and ~3 GiB at the gate's load: they stayed while it sat out, and the PC ran out
            // of memory all the same. The rejoin's sync makes the images again.)
            r.stats.released_for_pause = true;
            doing("sitting out frames");
            SNAPS.lock().clear();
            if r.ex.wait_idle().is_ok() {
                r.img.clear_used();
                let (_, _, _) = r.img.release_unused(&mut r.ex);
                crate::info!("native exec: sitting out frames: its snapshots and images given back");
            }
        }
        if EXEC_PAUSED.load(Ordering::Relaxed) {
            // (Sitting out frames for memory: what it holds dropped once, what comes discarded,
            // its flips counted, a check answered as not taken; the title syncs it when it
            // rejoins.)
            if r.queues.values().any(|q| !q.is_empty()) {
                let mut n = 0u64;
                EXEC_FLIPS_DONE.fetch_add(r.queues.values().map(|q| flips_of(q.iter())).sum::<u64>(), Ordering::Relaxed);
                for q in r.queues.values_mut() {
                    for o in q.drain(..) {
                        if let Op::Upload(v) = &o {
                            let bytes: u64 = v.iter().map(|i| i.1.len() as u64).sum();
                            QUEUED_BYTES.fetch_sub(bytes.min(QUEUED_BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
                        }
                        n += 1;
                    }
                }
                r.seqs.clear();
                r.pending_writes.clear();
                r.blocked.clear();
                r.stats.paused_drops += n;
                crate::info!("native exec: sitting out frames: {n} queued ops dropped");
            }
            let discard = |r: &mut Run, s: Sub| {
                QUEUED_BYTES.fetch_sub(s.upload_bytes.min(QUEUED_BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
                let f = flips_of(&s.ops);
                r.flips_in += f;
                EXEC_FLIPS_DONE.fetch_add(f, Ordering::Relaxed);
                r.stats.paused_drops += s.ops.len() as u64;
            };
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Msg::Sub(sub)) => discard(&mut r, sub),
                Ok(Msg::Frame(v)) => {
                    for sub in v {
                        discard(&mut r, sub);
                    }
                }
                Ok(Msg::Check(c)) => {
                    let _ = c.reply.send(CheckRep { text: "not taken: the executor sat out frames for memory".to_string(), synced: false, dropped_pages: Vec::new(), sync_hashes: HashMap::new() });
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            continue;
        }
        loop {
            // (Every frame drawn: no more taken while its queues are full; with nothing to
            // run it still takes one message at a time below, a wait's producer among them.)
            if continuous() && r.queues.values().map(|q| q.len()).sum::<usize>() >= MAX_QUEUED_OPS {
                r.stats.full_stops += 1;
                break;
            }
            match rx.try_recv() {
                Ok(Msg::Sub(s)) => r.take(s),
                Ok(Msg::Frame(v)) => {
                    for s in v {
                        r.take(s);
                    }
                }
                Ok(Msg::Check(c)) => check = Some(c),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }
        if r.lost.is_some() {
            // (Its device lost: what is queued is dropped, nothing runs again.)
            r.queues.values_mut().for_each(|q| q.clear());
            r.seqs.values_mut().for_each(|q| q.clear());
            r.pending_writes.clear();
            r.blocked.clear();
        } else if r.step() {
            EXEC_STARVED.store(false, Ordering::Relaxed);
            stall_said = false;
            continue;
        }
        let idle = r.queues.values().all(|q| q.is_empty());
        EXEC_STARVED.store(!idle && r.lost.is_none(), Ordering::Relaxed);
        if idle {
            if let Some(c) = check.take() {
                if Instant::now() < c.deadline {
                    let reply = c.reply.clone();
                    doing("a check (its queues drained)");
                    let rep = r.check(*c, true);
                    let _ = reply.send(rep);
                    r.holds += 1;
                    // (`DS_NATIVE_PRESENT_SAMPLE_AFTER=1`, diagnosis: the four pictures after it read back.)
                    if std::env::var("DS_NATIVE_PRESENT_SAMPLE_AFTER").ok().as_deref() == Some("1") {
                        r.sample_after = 4;
                    }
                }
                // (After the reply: pipelines made since saved to the cache's file.)
                if let Some(n) = r.ex.gpu.save_pipeline_cache() {
                    crate::info!("native exec: the pipeline cache saved ({n} bytes)");
                }
                continue;
            }
            let _ = r.ex.flush();
        } else {
            let _ = r.ex.flush();
            // (While a check holds the title nothing new arrives: a queue that waits
            // a second is not going to pass, and the check drops what is left.)
            let stuck = r.blocked.values().map(|t| t.elapsed()).min().is_some_and(|d| d > Duration::from_secs(1));
            if check.as_ref().is_some_and(|c| stuck || Instant::now() > c.deadline - Duration::from_secs(5)) {
                let c = check.take().unwrap();
                if Instant::now() < c.deadline {
                    let reply = c.reply.clone();
                    doing("a check (its queues blocked)");
                    let rep = r.check(*c, false);
                    let _ = reply.send(rep);
                    r.holds += 1;
                }
                continue;
            }
            if r.force() {
                continue;
            }
            // (A stall: every queue with work blocked 300 ms or more. What each waits on, and the
            // title's reads of GPU results waiting meanwhile, the first 40: at the level's first
            // frames the reads that wait for every walked submission went on without them after
            // a second while the executor sat still, 2026-12-04 early.)
            if !stall_said {
                if let Some(d) = r.blocked.values().map(|t| t.elapsed()).min().filter(|d| *d >= Duration::from_millis(300)) {
                    if r.queues.iter().all(|(q, v)| v.is_empty() || r.blocked.contains_key(q)) {
                        stall_said = true;
                        static STALLS: AtomicU64 = AtomicU64::new(0);
                        if STALLS.fetch_add(1, Ordering::Relaxed) < 40 {
                            crate::info!("native exec: stalled {:.0} ms at executor flip {} ({} of the title's reads of GPU results waiting): {}; other queues: {}", d.as_secs_f64() * 1e3, r.flips, READS_WAITING.load(Ordering::Relaxed), r.blocked_at(), r.front_kinds());
                        }
                    }
                }
            }
        }
        doing(if idle { "waiting for work" } else { "blocked waits" });
        let tw = Instant::now();
        let got = rx.recv_timeout(Duration::from_millis(if idle { 20 } else { 1 }));
        if idle {
            r.stats.idle += tw.elapsed();
        } else {
            r.stats.blocked += tw.elapsed();
        }
        r.publish();
        match got {
            Ok(Msg::Sub(s)) => r.take(s),
            Ok(Msg::Frame(v)) => {
                for s in v {
                    r.take(s);
                }
            }
            Ok(Msg::Check(c)) => check = Some(c),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Pages;

    #[test]
    fn written_word_runs_match_the_word_by_word_rule() {
        // (The rule `own_loads` used before, one lookup a word.)
        fn by_word(set: &Pages, a: u64, n: u32, tsharps: &[u64]) -> Vec<(u32, u32)> {
            let written = |k: u32| {
                let x = a + 4 * k as u64;
                set.overlaps(x, x + 4) && !tsharps.iter().any(|&t| t <= x && x < t + 32)
            };
            let mut out = Vec::new();
            let mut k = 0;
            while k < n {
                if !written(k) {
                    k += 1;
                    continue;
                }
                let k0 = k;
                while k < n && written(k) {
                    k += 1;
                }
                out.push((k0, k - k0));
            }
            out
        }
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        let mut runs = Vec::new();
        for _ in 0..20_000 {
            let mut set = Pages::default();
            for _ in 0..next(6) {
                let s = 1000 + next(600);
                set.add(s, s + 1 + next(40));
            }
            let a = 1000 + next(500);
            let n = next(100) as u32;
            let tsharps: Vec<u64> = (0..next(3)).map(|_| 1000 + next(600)).collect();
            super::written_word_runs(&set, a, n, &tsharps, &mut runs);
            assert_eq!(runs, by_word(&set, a, n, &tsharps), "set {:?} a {a} n {n} tsharps {tsharps:?}", set.intervals());
        }
    }

    #[test]
    fn page_intervals_merge_and_answer() {
        let mut p = Pages::default();
        p.add(10, 20);
        p.add(30, 40);
        assert!(p.contains(10) && p.contains(19) && !p.contains(20) && !p.contains(9));
        assert!(p.overlaps(15, 35) && p.overlaps(0, 11) && !p.overlaps(20, 30) && !p.overlaps(40, 50));
        // Joining, inside and spanning additions.
        p.add(20, 30);
        assert_eq!(p.0.len(), 1);
        assert_eq!(p.0.get(&10), Some(&40));
        p.add(12, 18);
        assert_eq!(p.0.len(), 1);
        p.add(5, 60);
        assert_eq!(p.0.len(), 1);
        assert_eq!(p.0.get(&5), Some(&60));
        p.add(70, 71);
        p.add(65, 72);
        assert_eq!(p.0.get(&65), Some(&72));
        assert!(p.contains(70) && !p.contains(64) && !p.contains(72));
    }

    #[test]
    fn page_interval_gaps() {
        let mut p = Pages::default();
        assert_eq!(p.gaps(0, 10), vec![(0, 10)]);
        p.add(10, 20);
        p.add(30, 40);
        assert_eq!(p.gaps(0, 50), vec![(0, 10), (20, 30), (40, 50)]);
        assert_eq!(p.gaps(12, 18), vec![]);
        assert_eq!(p.gaps(15, 35), vec![(20, 30)]);
        assert_eq!(p.gaps(10, 30), vec![(20, 30)]);
        assert_eq!(p.gaps(5, 10), vec![(5, 10)]);
        assert_eq!(p.gaps(40, 41), vec![(40, 41)]);
        assert_eq!(p.count(), 20);
        assert_eq!(p.intervals(), vec![(10, 20), (30, 40)]);
    }
}
