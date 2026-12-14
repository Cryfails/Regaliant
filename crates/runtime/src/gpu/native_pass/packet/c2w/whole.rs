//! C2W whole Spot depth pass, lead integration (DRAFT-C2W-PASSBUFFER section 6 "Lead integration" and its
//! amendments F1-F7). The CP walks the pass's packets from the bind to the close with the old core's execution
//! suppressed, records nothing for the GPU until the close, then records the whole pass into the batch that is
//! recording then (an exclusive, rollbackable suffix), hands the depth image back and goes on. Any refusal at or
//! before the close truncates the suffix and replays the retained interval once on the old core from the bind's
//! register snapshot. Off (not armed) this module does nothing: every entry returns before reading anything.
//!
//! Three seams keep the flow testable without a GPU or a live CP: `Port` (the CP: registers, snapshot, guest
//! words, its executor), `Backend` (the executor's pass, backing and recording operations) and `Facts` (what the
//! producer side proves: the target, the spot input, the draws' lowering). `Cp` and `Exec` implement the first two;
//! `Facts` is produced by `FactsSource`: the live source (`whole_facts::LiveFacts`) joins the producer seal's draw
//! receipts, the dp record built at the bind over copies of the pass's words (`whole_inputs`) and the accepted entry,
//! by equal packet address. Whatever no producer yet gives (the title's lifetimes, the emission and setter receipts,
//! the pair windows, the prior writes, the resource resolver) refuses by its own name, and the interval runs old, which
//! is the strict outcome. The slot bindings are resolved at the close (`close_inner`): after the dp record and the
//! backing recheck and before the SGPR upload, in one walk (`Backend::slot_walk`), then one commit, then the sampled
//! list, then the hazard check.
//! native: pass completion on the CP. Not yet checked.
#![allow(dead_code)] // The CP hooks and the live facts source land with the producer lanes.

use super::prepare::spot::{self as prep, PacketKind, PassWindow, PreparedSpot, SgprRoom};
use super::span_own;
pub(in crate::gpu) use super::whole_inputs::BindInputs;
use crate::gpu::desc::Tsharp;
use crate::gpu::native_pass::direct::{bindings::GuestWords, depth_slots::{SlotResolver, SlotStore}, ring::Uploaded, store_client::SettleSource};
use crate::gpu::native_pass::rres_settle::HeldEpoch;
use crate::gpu::exec::open_pass::{DrawWitness, OpenPass, PassRefusal, ReadGen, ReadKey};
use crate::gpu::exec::{Exec, open_pass, rres::{BackingHold, depth_pass::CloseInput, handback as hb}, settled::{Span, SpanPacket}};
use crate::gpu::images::{ImageKey, ProvenTarget};
use crate::gpu::native_pass::packet::{spot as seal, spot::SealWindow};
use crate::gpu::native_pass::sw_feed;
use crate::gpu::native_pass::clip::stamp::reach::PATH;
use crate::gpu::native_pass::packet::keymap::Settlement;
use crate::gpu::native_pass::direct::counts::{C2Phase, C2Price, PartPriceStart};
use crate::gpu::native_pass::report::{self, wholepass::{PassId, SetupExpected, SetupPhase, Side, Writer}};
use crate::gpu::flightrec;
use crate::hle::libs::{agc::pm4_hdr, agc_cmd::{DS_MAGIC, op}};
use ash::vk;
use parking_lot::Mutex;
use std::{collections::{BTreeMap, BTreeSet, btree_map::Entry}, sync::{Arc, atomic::{AtomicBool, AtomicU64, Ordering::Relaxed}}};

// ---------------------------------------------------------------------------------------------
// Arming and counts

static ARMED: AtomicBool = AtomicBool::new(false);

/// The whole-pass window arming (`report` sets it for a native window armed with `whole_pass`). Off it stays false.
/// Armed, it also arms the Spot capture with the window's `epoch` and `view` (so every pass gets its real view) and
/// starts the accounting of every Spot pass the capture opens (`spot_counting`); off, the accounting stays off.
pub(in crate::gpu) fn set_armed(on: bool, epoch: u64, view: u32) {
    ARMED.store(on, Relaxed);
    if on {
        reset_counts();
        seal::arm_window(epoch, u64::from(view));
        SPOT_EPOCH.store(epoch, Relaxed);
    } else {
        // Off: nothing of an earlier armed window stays to print as this window's `WHOLE_SPOT` counts (reset_counts also
        // zeroes `SPOT_EPOCH`).
        reset_counts();
    }
    // (The census arms and stops with the window; off it does nothing.)
    crate::gpu::native_pass::census::arm(on);
}

/// Whether whole passes may run: the boot's native hooks, the backing stamps, and the window's arming.
/// One relaxed load when off.
#[inline]
pub(in crate::gpu) fn armed() -> bool {
    ARMED.load(Relaxed) && crate::gpu::native_pass::requested_at_boot() && crate::gpu::images::backing_armed()
}

/// The refusal names this module adds (the names of `PassRefusal`, `prepare`, `handback`, `spot::Refusal` and the
/// backing stamp pass through under their own names).
pub(in crate::gpu) mod name {
    /// The CP is not in its plain serial main-graphics state (parallel run, held or past stretch, private recorder,
    /// no executor, a deferred or compute queue).
    pub const NOT_SERIAL: &str = "pass_cp_not_serial";
    /// The window is not one contiguous run of the buffer: a chain or a call that leaves it, an unreadable word.
    pub const NOT_CONTIGUOUS: &str = "pass_window_not_contiguous";
    /// A wait, a signal, an end of pipe, a release or a submission end is inside the interval.
    pub const WAIT_SIGNAL: &str = "pass_wait_signal_inside";
    /// The live facts source has no producer for the reader receipts and the accepted-entry join.
    pub const INPUTS: &str = "pass_inputs_unproduced";
    /// The CP's state changed inside the interval (a parallel run, a held stretch, another executor).
    pub const CP_CHANGED: &str = "pass_cp_changed";
    /// A draw's reads could not be read at the draw.
    pub const READS_UNREAD: &str = "pass_draw_reads_unread";
    /// The backing claim's disposition CAS was lost.
    pub const CLAIM_LOST: &str = "backing_claim_lost";
    /// The walk's dispatch count differs from the scan's: a packet was suppressed that the replay could not repeat.
    pub const UNSUPPRESSIBLE: &str = "pass_packet_unsuppressible";
    /// The pass's draw count differs from the seal's.
    pub const DRAW_COUNT: &str = "pass_draw_count_differs";
    /// The closing executor has no recording command buffer.
    pub const NO_CB: &str = "pass_no_command_buffer";
    /// The buffer ended, or the cursor passed the close, with the pass still open (the producer's own name).
    pub const UNCLOSED: &str = "spot_pass_unclosed";

    /// The depth target is not the one the title's depth table and the record's words agree on.
    pub const TARGET_UNPROVED: &str = "depth_target_unproved";
    pub const TARGET_DIFFERS: &str = "depth_target_differs";

    /// The CP reached a pair load (count above zero) inside the open pass that the bind's record holds no copy of: its
    /// values would be live and unproven. Not a `dp::Refusal` (7B matches those exhaustively); this module's own name.
    pub const PAIR_UNCOPIED: &str = "clip_pair_uncopied_at_use";

    /// A draw before the viewport bind: the draw is not a pass draw, so its depth table is not the capture's and no
    /// write list can be made for it. Not a `dp::Refusal`; this module's own name.
    pub const DRAW_OUTSIDE: &str = "draw_writes_outside_pass";

    /// The pass published, but its recording batch ended without being submitted (failed, discarded, or never settled:
    /// the settle runs only while the span lifetimes are active). The key map's records are not published and the credit
    /// is withdrawn. Not a `dp::Refusal`; this module's own name.
    pub const NOT_SUBMITTED: &str = "pass_batch_not_submitted";
    /// The batch the draws were recorded in is no longer the batch recording when the close hands its settlement over
    /// (a batch ended in between): the settlement cannot be put on the batch that submits the draws. Own name.
    pub const ISSUE_BATCH: &str = "pass_issue_batch_changed";

    /// The last draw's position after the draws were appended is not the position the boundary proof named before them
    /// (the spot input runs before the append, so its `last_draw` is a prediction until the real one agrees).
    pub const BOUNDARY_UNPROVED: &str = "boundary_unproved";

    /// A pending window the cursor was already past when the CP looked at it (its bind was never met).
    pub const BIND_PASSED: &str = "pass_bind_passed";
    /// A window the CP found in its root buffer that was still pending when the next root buffer began (a chain or a
    /// skip carried the cursor past its bind, or the walk ended first).
    pub const BIND_UNREACHED: &str = "pass_bind_unreached";
    /// The CP reached a pending bind with a parallel run planned (the CP's plan stops at a bind, so this is a gated next
    /// run planned in the stretch the bind settled): the window is named, the interval runs old.
    pub const BIND_INSIDE_RUN: &str = "pass_bind_inside_run";
    /// The settle at a pending bind ended past it (never expected: the stretch was past a run that ended after the bind):
    /// the window is named, not retried.
    pub const BIND_SETTLE_PAST: &str = "pass_bind_settle_past";
    /// The 65th window of a shard pushed out the oldest one before any root buffer had found it.
    pub const EVICTED: &str = "spot_window_evicted";
    /// A shard lock was busy at a root buffer's window lookup (an event: the shard's windows wait for the next lookup).
    pub const SHARD_BUSY: &str = "spot_shard_busy";
    /// A closed pass's window that no root buffer's lookup ever found (its bind lay in no depth-1 buffer the CP entered),
    /// counted once at the report.
    pub const OUTSIDE_ROOT: &str = "spot_bind_outside_root";
    /// A Spot open dropped on a busy shard lock, on a later epoch's shard, or with no store.
    pub const OPEN_BUSY: &str = "spot_open_busy";
    pub const OPEN_STALE: &str = "spot_open_stale_epoch";
    pub const OPEN_NO_STORE: &str = "spot_open_no_store";
    /// A Spot open dropped because its shard already held the most open passes it can.
    pub const OPEN_CAP: &str = "spot_open_cap";
    /// A pass replaced by a later open of the same producer before its close arrived (published unclosed).
    pub const REOPENED: &str = "spot_pass_reopened";
    /// A closed pass whose cursors were not both read, or whose bind lay after its close, with no refusal of its own.
    pub const CURSOR_UNREAD: &str = "spot_window_cursor_unread";
    pub const BIND_AFTER_CLOSE: &str = "spot_bind_after_close";
    /// The accounting's buckets that are not refusals.
    pub const PUBLISHED: &str = "published";
    pub const REPLAYED: &str = "replayed";
    /// Found at the report: still open, or queued with no outcome yet.
    pub const OPEN_AT_DISARM: &str = "spot_open_at_disarm";
    pub const UNRESOLVED: &str = "spot_window_unresolved";

    /// The store's binding layout of the pass's pair could not be read, so which resource kinds the pass binds is unknown.
    pub const LAYOUT_UNREAD: &str = "slot_layout_unread";

    pub const OWN: [&str; 21] = [NOT_SERIAL, NOT_CONTIGUOUS, WAIT_SIGNAL, INPUTS, CP_CHANGED, READS_UNREAD, CLAIM_LOST,
        UNSUPPRESSIBLE, DRAW_COUNT, NO_CB, UNCLOSED, TARGET_UNPROVED, TARGET_DIFFERS, PAIR_UNCOPIED, DRAW_OUTSIDE,
        NOT_SUBMITTED, ISSUE_BATCH, BOUNDARY_UNPROVED, LAYOUT_UNREAD, BIND_INSIDE_RUN, BIND_SETTLE_PAST];
}

#[derive(Default)]
struct Counts {
    opened: u64,
    published: u64,
    replayed: u64,
    refused: BTreeMap<&'static str, u64>,
    /// The scanned spans (bind to last draw) and the register-writing packets in them the settle's `Packets` rule would
    /// refuse as `in_span_writer`: SET packets and LOAD packets (`span_own::span_register_writers`).
    span_passes: u64,
    span_set_writers: u64,
    span_load_writers: u64,
    /// The scanned intervals (the whole scan, bind to close) that hold at least one LOAD packet: how many Spot passes
    /// have a pair load at all.
    span_load_passes: u64,
    /// The capture's seal, per closed pass (`spot_layers`): the passes sealed, the passes failing each seal condition (a
    /// pass adds to every name it fails), and the passes whose one failure is that name.
    layer_passes: u64,
    layers: BTreeMap<&'static str, u64>,
    layers_only: BTreeMap<&'static str, u64>,
    /// The CP's stop at a pending bind (`NPASS SPOT_CAPTURE`): runs planned under the bind's clip that ended at it (cuts),
    /// stretches settled at a bind, and the microseconds those settles took (the CP's wait on the run's chunks).
    bind_clips: u64,
    bind_settles: u64,
    bind_settle_us: u64,
}

static COUNTS: Mutex<Counts> = Mutex::new(Counts { opened: 0, published: 0, replayed: 0, refused: BTreeMap::new(),
    span_passes: 0, span_set_writers: 0, span_load_writers: 0, span_load_passes: 0, layer_passes: 0, layers: BTreeMap::new(),
    layers_only: BTreeMap::new(), bind_clips: 0, bind_settles: 0, bind_settle_us: 0 });

fn reset_counts() {
    *COUNTS.lock() = Counts::default();
    *LEDGER.lock() = Ledger::default();
    SPOT_EPOCH.store(0, Relaxed);
    SLICES.lock().clear();
    super::issues::reset();
}

/// The counters and the slice list are process-wide: every test that reads them, or renders their rows, takes this lock
/// (the whole.rs tests through `gate`, the c2w.rs row tests through `quiet`), so they run one at a time.
#[cfg(test)]
pub(in crate::gpu) use crate::mem::test_state::WHOLE as WHOLE_TEST;

/// The lock, with the counters and the slice list empty: a test that compares the whole `render` output starts here, so
/// no earlier test's counts show up as a `WHOLE_SPOT` row.
#[cfg(test)]
pub(in crate::gpu) fn quiet() -> Vec<crate::mem::test_state::GroupGuard> {
    let guard = crate::mem::test_state::whole();
    reset_counts();
    guard
}

/// One published pass's depth image, for the picture check's row (`NPASS SPOT_DEPTH`). Plain words only.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Slice {
    pass: Option<PassId>,
    seq: u64,
    key: (u64, i32, u32, u32, u32),
    mip: u32,
    layer: u32,
    draws: u32,
}

const SLICE_CAP: usize = 256;
static SLICES: Mutex<Vec<Slice>> = Mutex::new(Vec::new());

fn note_slice(slice: Slice) {
    let mut slices = SLICES.lock();
    if slices.len() < SLICE_CAP { slices.push(slice); }
}

fn count_open() { COUNTS.lock().opened += 1; }

/// A run planned under a pending bind's clip ended at the bind (a cut). Armed windows only: the CP calls it with a pass
/// pending or open.
pub(in crate::gpu) fn count_bind_cut() { COUNTS.lock().bind_clips += 1; }

/// A stretch past a run was settled at a pending bind, which took `us` microseconds.
pub(in crate::gpu) fn count_bind_settle(us: u64) {
    let mut counts = COUNTS.lock();
    counts.bind_settles += 1;
    counts.bind_settle_us += us;
}

/// (cuts, settles, settle microseconds) of this window.
pub(in crate::gpu) fn bind_totals() -> (u64, u64, u64) {
    let c = COUNTS.lock();
    (c.bind_clips, c.bind_settles, c.bind_settle_us)
}

fn count_published() { COUNTS.lock().published += 1; }

fn count_replay() { COUNTS.lock().replayed += 1; }

/// The packets of a scan from the bind to its last draw (the span the close lists, before the members are known): empty
/// when the scan is broken, has no draw, or its kinds do not line up with its packets.
fn span_to_last_draw(scan: &Scan) -> &[SpanPacket] {
    if scan.broken || scan.kinds.len() != scan.packets.len() { return &[]; }
    scan.kinds.iter().rposition(|kind| *kind == PacketKind::Draw).map_or(&[], |last| &scan.packets[..=last])
}

/// Counts the SET and LOAD packets of a scanned span that the settle's `Packets` rule refuses as
/// `in_span_writer` (the NPASS SPOT_SPAN_WRITERS row), and the intervals whose whole scan holds a LOAD packet (the row's
/// `load_passes`, over every scanned packet and not only the span to the last draw, so a load after the last draw counts).
/// Called at the bind, which only runs armed: off, nothing runs.
fn count_span_writers(scan: &Scan) {
    let span = span_to_last_draw(scan);
    let load_pass = span_own::span_register_writers(&scan.packets).1 > 0;
    if span.is_empty() && !load_pass { return; }
    let (sets, loads) = if span.is_empty() { (0, 0) } else { span_own::span_register_writers(span) };
    let mut counts = COUNTS.lock();
    if !span.is_empty() {
        counts.span_passes += 1;
        counts.span_set_writers += sets;
        counts.span_load_writers += loads;
    }
    counts.span_load_passes += u64::from(load_pass);
}

/// (scanned spans, SET packets, LOAD packets, intervals holding a LOAD packet) the settle's `Packets` rule would refuse
/// as `in_span_writer`.
pub(in crate::gpu) fn span_writer_totals() -> (u64, u64, u64, u64) {
    let c = COUNTS.lock();
    (c.span_passes, c.span_set_writers, c.span_load_writers, c.span_load_passes)
}

/// Counts a refusal by name. Armed paths only.
pub(in crate::gpu) fn count_refusal(why: &'static str) { *COUNTS.lock().refused.entry(why).or_insert(0) += 1; }

/// (opened, published, replayed, refusals by name) of this window.
pub(in crate::gpu) fn totals() -> (u64, u64, u64, Vec<(&'static str, u64)>) {
    let c = COUNTS.lock();
    (c.opened, c.published, c.replayed, c.refused.iter().map(|(n, c)| (*n, *c)).collect())
}

// ---------------------------------------------------------------------------------------------
// Every Spot pass the capture opened ends in one named bucket (round 12)

/// The epoch of the window whose Spot passes are being accounted (set by `set_armed`); 0 off. Every hook below tests
/// it first, so off nothing runs but that one relaxed load.
static SPOT_EPOCH: AtomicU64 = AtomicU64::new(0);

type PassAt = (u64, u64);

/// The accounting. `opened` counts the passes the capture opened (every Spot open it was asked for, lost ones included).
/// `fates` holds each pass's one outcome by (producer, bind serial): published, replayed, or a refusal's name. A pass named
/// twice keeps its first outcome and counts in `refated`, which the report prints. `found` holds the windows some root
/// buffer's lookup returned (a lookup removes what it returns, so each window is found once). `pairs` holds the shader
/// pair class of each pass whose draws' pairs were read (`spot_pair`); a pass with none is `Unresolved`.
#[derive(Default)]
struct Ledger {
    opened: u64,
    fates: BTreeMap<PassAt, &'static str>,
    found: BTreeSet<PassAt>,
    refated: u64,
    pairs: BTreeMap<PassAt, PairKind>,
}

static LEDGER: Mutex<Ledger> = Mutex::new(Ledger { opened: 0, fates: BTreeMap::new(), found: BTreeSet::new(), refated: 0, pairs: BTreeMap::new() });

/// The one Spot shader pair that binds no image or sampler (`vs`, `ps` code hashes; KB rperf-r365).
const PAIR_22D: (u64, u64) = (0x22d2_5010_1b38_605c, 0x4529_5a6a_c80f_2c33);

/// The shader pair class of a pass, for `NPASS SPOT_FATE_PAIR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PairKind {
    /// Every draw's pair is proven and is `PAIR_22D`.
    Pair22d,
    /// Every draw's pair is proven and none is `PAIR_22D`.
    Other,
    /// Any draw's pair unproven, no draw, or `PAIR_22D` mixed with another pair.
    Unresolved,
}

/// The shader pair of each draw of the pass `(producer, serial)` as its draw receipts proved it (`None`: not proven; `ps`
/// `None`: no pixel stage), classified once per pass (the first call stays). Count only. The bind calls it with
/// `Facts::shader_pairs` while the window counts: the code hash of each draw's proven pair headers. (The executor's
/// `DrawPair` read belongs to the Spot capture tool, which runs only with `DS_SPOTCAP=1` and its own CP loops; it is not
/// used here.)
pub(in crate::gpu) fn spot_pair(epoch: u64, producer: u64, serial: u64, draws: &[Option<(u64, Option<u64>)>]) {
    if !spot_counting(epoch) { return; }
    let kind = if draws.is_empty() || draws.iter().any(Option::is_none) {
        PairKind::Unresolved
    } else {
        let hits = draws.iter().flatten().filter(|&&(vs, ps)| (vs, ps) == (PAIR_22D.0, Some(PAIR_22D.1))).count();
        match hits { 0 => PairKind::Other, n if n == draws.len() => PairKind::Pair22d, _ => PairKind::Unresolved }
    };
    LEDGER.lock().pairs.entry((producer, serial)).or_insert(kind);
}

/// Whether `epoch` is the window being accounted.
#[inline]
pub(in crate::gpu) fn spot_counting(epoch: u64) -> bool { epoch != 0 && SPOT_EPOCH.load(Relaxed) == epoch }

/// The capture opened one more pass (before it knows whether the open held).
pub(in crate::gpu) fn spot_opened(epoch: u64) {
    if spot_counting(epoch) { LEDGER.lock().opened += 1; }
}

/// One outcome for the pass `(producer, serial)`: kept if it is the pass's first.
pub(in crate::gpu) fn spot_fate(epoch: u64, producer: u64, serial: u64, name: &'static str) {
    if !spot_counting(epoch) { return; }
    let mut ledger = LEDGER.lock();
    match ledger.fates.entry((producer, serial)) {
        Entry::Vacant(slot) => { slot.insert(name); }
        Entry::Occupied(_) => ledger.refated += 1,
    }
}

/// One closed pass's seal, every condition it fails (`failed`: names, each once; empty: the seal holds). Count only: the
/// pass is still refused by its first name, and nothing else changes. A pass failing two conditions adds to both and to
/// no `only_` bucket.
pub(in crate::gpu) fn spot_layers(epoch: u64, failed: &[&'static str]) {
    if !spot_counting(epoch) { return; }
    let mut counts = COUNTS.lock();
    counts.layer_passes += 1;
    for &name in failed { *counts.layers.entry(name).or_insert(0) += 1; }
    if let [only] = failed { *counts.layers_only.entry(only).or_insert(0) += 1; }
}

/// The seal's layers so far, for a test: (passes sealed, per condition, only conditions).
#[cfg(test)]
pub(in crate::gpu) fn layers_for_test() -> (u64, Vec<(&'static str, u64)>, Vec<(&'static str, u64)>) {
    let c = COUNTS.lock();
    (c.layer_passes, c.layers.iter().map(|(n, k)| (*n, *k)).collect(), c.layers_only.iter().map(|(n, k)| (*n, *k)).collect())
}

/// A pass dropped by name: counted as a token of the `WHOLE_SPOT` row and as the pass's outcome.
pub(in crate::gpu) fn spot_drop(epoch: u64, producer: u64, serial: u64, name: &'static str) {
    if !spot_counting(epoch) { return; }
    count_refusal(name);
    spot_fate(epoch, producer, serial, name);
}

/// An event with no pass of its own (a busy shard at a lookup): counted as a token only.
pub(in crate::gpu) fn spot_event(epoch: u64, name: &'static str) {
    if spot_counting(epoch) { count_refusal(name); }
}

/// The windows a root buffer's lookup returned: found by some CP, so a later eviction is not a window nobody saw.
fn spot_found(windows: &[SealWindow]) {
    let Some(first) = windows.first() else { return };
    if !spot_counting(first.epoch) { return; }
    let mut ledger = LEDGER.lock();
    ledger.found.extend(windows.iter().map(|w| (w.producer, w.bind_serial)));
}

/// `spot_found` for a test of the capture's eviction.
#[cfg(test)]
pub(in crate::gpu) fn spot_found_for_test(windows: &[SealWindow]) { spot_found(windows); }

/// The oldest window of a full shard was pushed out. Only a window no lookup ever found is a pass lost: a found window has
/// its own outcome (or is still pending in a CP, which will name it).
pub(in crate::gpu) fn spot_evicted(epoch: u64, window: &SealWindow) {
    if !spot_counting(epoch) { return; }
    let seen = LEDGER.lock().found.contains(&(window.producer, window.bind_serial));
    if !seen { spot_drop(epoch, window.producer, window.bind_serial, name::EVICTED); }
}

/// What the report finds in the capture once the window ended, and the accounting's sums.
struct SpotState {
    counters: seal::Counters,
    open_at_disarm: u64,
    opened: u64,
    /// Outcomes by name, from the passes' own fates.
    fates: BTreeMap<&'static str, u64>,
    refated: u64,
    /// The same buckets as `fates` and the three below, split by shader pair class (`PairKind` order), and how many passes
    /// had their pairs read at all.
    by_pair: [BTreeMap<&'static str, u64>; 3],
    pairs_read: usize,
    /// Passes still open with no outcome, queued windows no lookup found, queued windows found but with no outcome yet.
    open_unnamed: u64,
    outside_root: u64,
    unresolved: u64,
    /// The seal's layers: passes sealed, and the per-condition and only-condition counts.
    layer_passes: u64,
    layers: Vec<(&'static str, u64)>,
    layers_only: Vec<(&'static str, u64)>,
    /// The receipts the cb-init hook made for this window's identity and the microseconds they took.
    cbinit: (u64, u64),
}

impl SpotState {
    fn accounted(&self) -> u64 { self.fates.values().sum::<u64>() + self.open_unnamed + self.outside_root + self.unresolved }
}

fn spot_state(epoch: u64) -> SpotState {
    let counters = seal::counters(epoch);
    let open_at_disarm = seal::open_at_disarm(epoch);
    let (open, queued) = seal::pass_keys(epoch);
    let ledger = LEDGER.lock();
    let mut fates = BTreeMap::new();
    for name in ledger.fates.values() { *fates.entry(*name).or_insert(0u64) += 1; }
    let kind_of = |key: &PassAt| ledger.pairs.get(key).copied().unwrap_or(PairKind::Unresolved) as usize;
    let mut by_pair: [BTreeMap<&'static str, u64>; 3] = Default::default();
    for (key, name) in &ledger.fates { *by_pair[kind_of(key)].entry(*name).or_insert(0) += 1; }
    let open_unnamed_keys: Vec<&(u64, u64)> = open.iter().filter(|k| !ledger.fates.contains_key(k)).collect();
    let open_unnamed = open_unnamed_keys.len() as u64;
    for key in open_unnamed_keys { *by_pair[kind_of(key)].entry(name::OPEN_AT_DISARM).or_insert(0) += 1; }
    // (A window a lookup returned left the shard's list: found, with no outcome, it is still unresolved. A queued window
    // some lookup found is the same pass, counted once.)
    let mut outside_root = 0;
    let mut stranded: BTreeSet<PassAt> = ledger.found.iter().filter(|k| !ledger.fates.contains_key(k)).copied().collect();
    for key in queued.iter().filter(|k| !ledger.fates.contains_key(k)) {
        if ledger.found.contains(key) { stranded.insert(*key); } else {
            outside_root += 1;
            *by_pair[kind_of(key)].entry(name::OUTSIDE_ROOT).or_insert(0) += 1;
        }
    }
    let unresolved = stranded.len() as u64;
    for key in &stranded { *by_pair[kind_of(key)].entry(name::UNRESOLVED).or_insert(0) += 1; }
    let counts = COUNTS.lock();
    SpotState { counters, open_at_disarm, opened: ledger.opened, fates, refated: ledger.refated, by_pair, pairs_read: ledger.pairs.len(),
        open_unnamed, outside_root, unresolved,
        layer_passes: counts.layer_passes, layers: counts.layers.iter().map(|(n, c)| (*n, *c)).collect(),
        layers_only: counts.layers_only.iter().map(|(n, c)| (*n, *c)).collect(), cbinit: crate::gpu::native_pass::order::cbinit_cost() }
}

/// The capture's counters and the accounting, after the `WHOLE_SPOT` row (armed windows only). `NPASS SPOT_CAPTURE` has
/// every field of the capture's counters, zero or not, and `open_at_disarm`. `NPASS SPOT_ACCOUNT` checks the sum: every
/// pass the capture opened (`opened_by_capture`) is `accounted` in exactly one bucket (published, replayed, a refusal's name,
/// or found at the report still open or still queued); a difference prints as `unaccounted=` (signed, never hidden), and
/// a pass named twice as `refated=`.
fn render_spot(out: &mut String, label: &str, view: &str, state: &SpotState) {
    use std::fmt::Write;
    let c = &state.counters;
    // (The CP's stop at a pending bind: not WHOLE_SPOT tokens, whose named counts must add to `refused`.)
    let (bind_clips, bind_settles, bind_settle_us) = bind_totals();
    let _ = writeln!(out, "NPASS SPOT_CAPTURE label={label} view={view} opens_seen={} closes={} skipped_in_flight={} orphan_closes={} passes_reopened={} passes_lost={} open_at_disarm={} cbinit_receipts={} cbinit_us={} bind_clips={bind_clips} bind_settles={bind_settles} bind_settle_us={bind_settle_us} max_draws={} capacity_refused={}",
        c.opens_seen, c.closes, c.skipped_in_flight, c.orphan_closes, c.passes_reopened, c.passes_lost, state.open_at_disarm,
        state.cbinit.0, state.cbinit.1, c.max_draws, c.capacity_refused);
    let accounted = state.accounted();
    let _ = write!(out, "NPASS SPOT_ACCOUNT label={label} view={view} opened_by_capture={} accounted={accounted}", state.opened);
    let unaccounted = i128::from(state.opened) - i128::from(accounted);
    if unaccounted != 0 { let _ = write!(out, " unaccounted={unaccounted}"); }
    let _ = write!(out, " refated={}", state.refated);
    let mut buckets = state.fates.clone();
    for (name, count) in [(name::OPEN_AT_DISARM, state.open_unnamed), (name::OUTSIDE_ROOT, state.outside_root), (name::UNRESOLVED, state.unresolved)] {
        if count != 0 { *buckets.entry(name).or_insert(0) += count; }
    }
    for (name, count) in &buckets { let _ = write!(out, " {name}={count}"); }
    let _ = writeln!(out);
    // The same accounting by shader pair: one row for the buffer-only pair, one for every other proven pair, one for the
    // passes with an unproven or mixed pair (all of them while no draw's pair is read).
    for (kind, pair) in [(PairKind::Pair22d, format!("{:#x}:{:#x}", PAIR_22D.0, PAIR_22D.1)),
        (PairKind::Other, "other".to_owned()), (PairKind::Unresolved, "unresolved".to_owned())]
    {
        let fates = &state.by_pair[kind as usize];
        let _ = write!(out, "NPASS SPOT_FATE_PAIR label={label} view={view} pair={pair} passes={}", fates.values().sum::<u64>());
        for (name, count) in fates { let _ = write!(out, " {name}={count}"); }
        if kind == PairKind::Unresolved && state.pairs_read == 0 { let _ = write!(out, " why=no_proven_pair_read"); }
        let _ = writeln!(out);
    }
    // The seal's layers: every condition a closed pass fails, not only its first (a pass can add to several).
    let _ = write!(out, "NPASS SPOT_LAYERS label={label} view={view} passes={}", state.layer_passes);
    for (name, count) in &state.layers { let _ = write!(out, " {name}={count}"); }
    for (name, count) in &state.layers_only { let _ = write!(out, " only_{name}={count}"); }
    let _ = writeln!(out);
}

/// Arms the accounting for a test (the epoch of the test's windows).
#[cfg(test)]
pub(in crate::gpu) fn spot_arm_for_test(epoch: u64) { SPOT_EPOCH.store(epoch, Relaxed); }

/// The window's whole-pass rows. Nothing off (no pass was seen). `NPASS WHOLE_SPOT` counts every outcome by name.
/// `NPASS SPOT_DEPTH` is the scored Spot depth slice row for the proof's picture check (PROOF1 line 4): one per
/// published pass, with the pass id, flip, the image's key and the draw count. `saved=1` with the readback's
/// statistics when `pass_readback`'s row finished (T4), else `saved=0 pixels=unavailable` (with `why=` when the
/// readback failed); the scorer reads an unsaved row as present but unsaved.
pub(in crate::gpu) fn render_rows(out: &mut String, label: &str, view: Option<u32>) {
    use std::fmt::Write;
    let (opened, published, replayed, mut refused) = totals();
    let view = view.map_or_else(|| "unknown".to_owned(), |v| v.to_string());
    // The accounting (armed windows only): what the report finds in the capture, and the lookups' never-found windows.
    let epoch = SPOT_EPOCH.load(Relaxed);
    let spot = (epoch != 0).then(|| spot_state(epoch));
    if let Some(state) = spot.as_ref().filter(|s| s.outside_root != 0) {
        refused.push((name::OUTSIDE_ROOT, state.outside_root));
        refused.sort_by_key(|(name, _)| *name);
    }
    if opened == 0 && refused.is_empty() && spot.is_none() {
        // (A key map lookup can be refused with no pass open: the row stands alone, and prints nothing with no count.)
        super::issues::render_row(out, label, &view);
        return;
    }
    let total: u64 = refused.iter().map(|(_, c)| c).sum();
    let _ = write!(out, "NPASS WHOLE_SPOT label={label} view={view} opened={opened} published={published} replayed={replayed} refused={total}");
    for (name, count) in &refused { let _ = write!(out, " {name}={count}"); }
    let _ = writeln!(out);
    if let Some(state) = &spot { render_spot(out, label, &view, state); }
    // The register-writing packets the settle's `Packets` rule refuses in the scanned spans (nothing before a bind).
    let (passes, sets, loads, load_passes) = span_writer_totals();
    if passes != 0 || load_passes != 0 {
        let _ = writeln!(out, "NPASS SPOT_SPAN_WRITERS label={label} view={view} passes={passes} set_writers={sets} load_writers={loads} load_passes={load_passes}");
    }
    // The key map's live publication (nothing unless something was counted).
    super::issues::render_row(out, label, &view);
    // The readback rows finished so far (T4: `pass_readback` recorded the copy after each publish), matched to the
    // slices in publish order by the image key, mip and layer.
    let mut rows = crate::gpu::exec::open_pass::pass_readback::take_rows();
    for s in SLICES.lock().iter() {
        let pass = s.pass.map_or_else(|| "unknown".to_owned(), |p| p.to_string());
        let (base, format, w, h, layers) = s.key;
        let row = rows.iter().position(|r| r.key == s.key && r.mip == s.mip && r.layer == s.layer).map(|i| rows.remove(i));
        let pixels = match row.map(|r| r.outcome) {
            Some(crate::gpu::exec::open_pass::pass_readback::Outcome::Saved(stats)) => format!("saved=1 {}", stats.detail()),
            Some(crate::gpu::exec::open_pass::pass_readback::Outcome::Failed(why)) => format!("saved=0 pixels=unavailable why={why}"),
            None => "saved=0 pixels=unavailable".to_owned(),
        };
        let _ = writeln!(out, "NPASS SPOT_DEPTH label={label} view={view} pass_id={pass} seq={} base={base:#x} format={format} width={w} height={h} layers={layers} mip={} layer={} draws={} published=1 {pixels}", s.seq, s.mip, s.layer, s.draws);
    }
    // The census rows (T6), after this window's own: nothing without an attempt.
    crate::gpu::native_pass::census::render_rows(out, label, &view);
}

// ---------------------------------------------------------------------------------------------
// The scan: admission over the sealed interval

/// What the scan of the bind-to-close interval found, from the guest words themselves (the producer seal's
/// window), before the CP executes any packet of it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct Scan {
    pub kinds: Vec<PacketKind>,
    /// A wait, signal, EOP, release or submission end is inside.
    pub wait_signal: bool,
    /// The window leaves the contiguous run (a chain, an unreadable or malformed word, a call too deep).
    pub broken: bool,
    /// The draw packets the interval holds, in execution order (the children's included).
    pub draws: u32,
    /// The dispatch packets (clear fills) the interval holds.
    pub dispatches: u32,
    /// Every packet of the interval in the order the scan met them (the children's inside their call): its address, header
    /// and first two payload dwords. The close lists the span from the bind to the last member draw from it.
    pub packets: Vec<SpanPacket>,
}

const SCAN_DEPTH: u32 = 4;
const SCAN_WORDS: usize = 4096;

/// Walks `[from, to)` of guest words through `read` (a dword at an address, None unreadable), following indirect-buffer
/// calls into their children (depth-limited), and classifies each packet. Strict: any kind not on
/// `PacketKind::admitted` stays in `kinds` for `admit_bind` to refuse by name; a chain packet or a word that does not
/// parse breaks the window.
pub(in crate::gpu) fn scan_interval(read: &dyn Fn(u64) -> Option<u32>, from: u64, to: u64) -> Scan {
    let mut scan = Scan::default();
    let mut budget = SCAN_WORDS;
    scan_range(read, from, to, 0, &mut scan, &mut budget);
    scan
}

fn scan_range(read: &dyn Fn(u64) -> Option<u32>, from: u64, to: u64, depth: u32, scan: &mut Scan, budget: &mut usize) {
    let mut at = from;
    while at < to && !scan.broken {
        let Some(h) = read(at) else { scan.broken = true; return };
        match h >> 30 {
            // Type 2 filler: one dword, inert.
            2 => {
                scan.packets.push(SpanPacket { at, header: h, first: 0, second: 0 });
                at += 4;
                scan.kinds.push(PacketKind::Nop);
                continue;
            }
            3 => {}
            _ => { scan.broken = true; return }
        }
        let n = u64::from((h >> 16) & 0x3FFF) + 1;
        let end = at + 4 * (n + 1);
        if end > to || *budget < (n + 1) as usize { scan.broken = true; return }
        *budget -= (n + 1) as usize;
        let p = |i: u64| read(at + 4 * (1 + i));
        // The span's packet: the first two payload dwords (an absent one is zero). A payload dword that cannot be read is a
        // packet the settle's rule could not classify: the window is not one the walk can vouch for.
        let (Some(first), Some(second)) = (p(0), if n >= 2 { p(1) } else { Some(0) }) else { scan.broken = true; return };
        scan.packets.push(SpanPacket { at, header: h, first, second });
        let opcode = (h >> 8) & 0xFF;
        if h & 1 != 0 {
            // A predicated packet: the old core does not apply the predicate, the replay would differ.
            scan.kinds.push(PacketKind::Unread);
            at = end;
            continue;
        }
        match opcode {
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX | op::SET_UCONFIG_REG
            | op::SET_UCONFIG_REG_INDEX | op::INDEX_TYPE | op::INDEX_BASE | op::INDEX_BUFFER_SIZE | op::NUM_INSTANCES
            | op::SET_BASE | op::CONTEXT_CONTROL | op::CLEAR_STATE => scan.kinds.push(PacketKind::State),
            op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_MULTI_AUTO => {
                scan.kinds.push(PacketKind::Draw);
                scan.draws += 1;
            }
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => {
                scan.kinds.push(PacketKind::ClearFill);
                scan.dispatches += 1;
            }
            op::NOP => {
                // A private NOP is the game's own operation (flip, marker, context state, branch ...): its effect is
                // not one the suppressed walk repeats, so it is not admitted. Padding and plain markers are inert.
                if n >= 2 && p(0) == Some(DS_MAGIC) { scan.kinds.push(PacketKind::Unread) } else { scan.kinds.push(PacketKind::Nop) }
            }
            // A pair load admitted only in its one exact form (the header the bind's copy requires): its table is copied at
            // the bind and re-read at use. A resized load never matches; SH and UCONFIG loads stay `Unread` (R-RES never
            // owns them); a predicated one was made `Unread` above.
            op::LOAD_CONTEXT_REG_INDEX if h == pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false) => scan.kinds.push(PacketKind::PairLoad),
            op::WRITE_DATA => scan.kinds.push(PacketKind::WriteData),
            op::DMA_DATA => scan.kinds.push(PacketKind::DmaData),
            op::COPY_DATA => scan.kinds.push(PacketKind::CopyData),
            op::EVENT_WRITE => {
                // ZPASS_DONE (0x15) is a query event; any other event is a flush or marker the old core notes as a
                // barrier, which the replay would note twice.
                let kind = if p(0).is_some_and(|w| w & 0x3F == 0x15) { PacketKind::ZpassEvent } else { PacketKind::QueryEvent };
                scan.kinds.push(kind);
            }
            op::RELEASE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64 | op::COND_WRITE => {
                scan.wait_signal = true;
                scan.kinds.push(PacketKind::Unread);
            }
            op::INDIRECT_BUFFER => {
                let (Some(lo), Some(hi), Some(c)) = (p(0), p(1), p(2)) else { scan.broken = true; return };
                let (base, size) = ((u64::from(hi) << 32) | u64::from(lo & !3), u64::from(c & 0xF_FFFF));
                if c & (1 << 20) != 0 || depth + 1 > SCAN_DEPTH || size == 0 {
                    // A chain leaves the window and never returns; too deep or empty is not walked.
                    scan.broken = true;
                    return;
                }
                scan.kinds.push(PacketKind::IbChain);
                scan_range(read, base, base + 4 * size, depth + 1, scan, budget);
            }
            _ => scan.kinds.push(PacketKind::Unread),
        }
        at = end;
    }
}

/// The admission decision over a scan: the bind-admission whitelist (F4) and the window facts. Names the refusal.
pub(in crate::gpu) fn admit(scan: &Scan) -> Result<(), &'static str> {
    if scan.broken { return Err(name::NOT_CONTIGUOUS); }
    if scan.wait_signal { return Err(name::WAIT_SIGNAL); }
    prep::admit_bind(&scan.kinds)
}

// ---------------------------------------------------------------------------------------------
// The ports

/// The CP, as the pass needs it. `Cp` implements it; tests use a fake.
pub(in crate::gpu) trait Port {
    /// A register snapshot, to replay the interval from.
    type State;
    type B: Backend;
    /// Ok when the CP is the plain serial main graphics CP at its root buffer: no parallel run, no held or past
    /// stretch, no rewind, no native span open, a graphics queue, and an executor that is not deferred or private.
    fn serial(&self) -> Result<(), &'static str>;
    /// The submission's accepted-buffer ordinal and the submission ordinal (for the pass id).
    fn place(&self) -> (u32, u32);
    /// A context register's word as the CP register file holds it (None: not valid/unread).
    fn ctx(&self, index: u32) -> Option<u32>;
    fn save(&self) -> Self::State;
    fn restore(&mut self, state: &Self::State);
    fn backend(&mut self) -> Option<&mut Self::B>;
    /// The accepted entry the CP is in (the epoch is the seal's): the identity the bind's inputs are built for (F1).
    /// A test port has none.
    fn accepted(&self, epoch: u64) -> Option<super::depth_pass::Accepted> { let _ = epoch; None }
    /// The indirect-buffer path the CP runs the packet it is at: (how many buffers deep, the INDIRECT_BUFFER packets that
    /// called the packet's buffer, outermost first). None: not proven. The CP holds its depth, not the caller addresses,
    /// so only a packet in the root buffer's own words (depth 0, no callers) has one.
    fn ib_path(&self) -> Option<(u8, [u64; PATH])> { None }
}

/// A fact that a window event did NOT happen (`handback::Window`'s `Proved<()>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Fact {
    /// Proved it did not happen.
    Absent,
    /// It happened.
    Yes,
    Unproved(&'static str),
}

/// The window facts the close hands R-RES (`handback::Window`), each `Absent` only when proved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct WindowFacts {
    pub batch_end_unproved: Fact,
    pub closing_private: Fact,
    pub seal_wait_signal_or_submit: Fact,
    pub flush_serves_wait: Fact,
}

/// The close's own facts (R-RES `CloseInput`, without the handles the executor adds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct CloseFacts {
    /// The suffix's Begin depth view (GENERAL). None: the suffix began no instance.
    pub view: Option<vk::ImageView>,
    pub area: (u32, u32),
    /// (Bk, command-buffer uses at the suffix's last draw).
    pub last_draw: (u64, u64),
    pub window: WindowFacts,
    /// "native pass room" batch ends the close owes (0 or 1).
    pub room_batch_ends: u64,
}

/// What the close's slot walk hands the facts: the resolver of the one placement walk, the settle source, a fresh guest
/// reader (for the re-read of the bind's reads), the native store (looked up again at the close: the facts hold no
/// handle), the mapping generation now and the pass's write set (`SlotEnd::written`), which no kept read may overlap.
pub(in crate::gpu) struct SlotClose<'a> {
    pub resolver: &'a mut dyn SlotResolver,
    pub settle: &'a mut dyn SettleSource,
    pub guest: &'a mut dyn GuestWords,
    pub store: &'a dyn SlotStore,
    pub map_gen: u64,
    /// The pass's own write set as (base, len), or the name it is not proven under (`slot_write_set_unproven`).
    pub written: Result<&'a [(u64, u64)], &'static str>,
}

/// What the close's slot walk needs besides the draws: the settle's span, and the proofs `finish` needs.
pub(in crate::gpu) struct SlotEnd<'a> {
    /// The packets from the part's open (the bind) to its last member draw, in the scan's order. Empty: no span could be
    /// listed (a member is not among the scanned packets), and the settle of the copied ranges refuses by its own name.
    pub packets: &'a [SpanPacket],
    /// The member draws' packet addresses, in packet order.
    pub members: &'a [u64],
    /// The pass's own write set: the target's depth, stencil and HTILE ranges. Err: not proven (by name).
    pub written: Result<Vec<(u64, u64)>, &'static str>,
    /// Streamout and the stage modes are off at every member draw, proven by the record's protected register words
    /// (`span_own`). Err: the name it refuses under (`slot_streamout_unproven` until every member's four registers are
    /// proven, then `own_streamout` or `own_stages` for a value that is on).
    pub streamout: Result<(), &'static str>,
    /// The packets of the span the pass owns (its members, its pair loads, its clear fill), strictly increasing by
    /// address, each inside the record's protected words. For R-RES's own-packet span rule; empty when the span could not
    /// be listed or the record is refused.
    pub own: &'a [span_own::OwnPacket],
    /// Why no span could be listed: the record's veto by its own name (`clip_stamp_writes_unknown` until D154), or
    /// `own_unprotected`. When Err, `packets` and `own` are empty, and the close refuses by this name.
    pub refused: Result<(), &'static str>,
}

/// A resolver the close can run in the executor: the `SlotResolver` calls, then the end of its walk. `finish` takes the
/// pass's write set and gives the held answers for the one commit (None: it placed nothing, there is nothing to commit).
pub(in crate::gpu) trait CloseResolver: SlotResolver + Sized {
    fn finish(self, written: &[(u64, u64)]) -> Result<Option<crate::gpu::native_pass::rres_slot::Closing>, &'static str>;
}

/// The executor's operations the pass needs, over its own state only.
pub(in crate::gpu) trait Backend {
    /// The proved record of the pass (R-RES `PassRecord`, with the claim and the target).
    type Record;
    /// What the finish established (R-RES `FinishedDepth`).
    type Done;
    fn pass_open(&mut self, id: u64, open: u32, close: u32, regs: Vec<(u32, u32)>) -> Result<(), PassRefusal>;
    fn pass_take(&mut self, id: u64) -> Result<OpenPass, PassRefusal>;
    fn pass_drop(&mut self, why: PassRefusal) -> Option<u64>;
    fn pass_veto(&mut self, why: PassRefusal);
    fn pass_witness(&mut self, w: DrawWitness);
    /// The backing claim at the bind (R-RES `claim_backing`). Never `Ok(None)` except in a test backend.
    fn claim(&mut self, facts: &dyn Facts) -> Result<Option<BackingHold>, &'static str>;
    /// The hazard check over the target's key and the images the draws sample (`sampled`: each T# with its read
    /// generation), added to `keys`.
    fn hazards(&self, sampled: &[(Tsharp, u64)], keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal>;
    /// Whether the close's resolver can answer at all (cost fix): a static unavailability is the name every call of it
    /// would refuse under. Checked at the bind, before the claim, so the interval runs old with nothing suppressed and no
    /// replay; the close still re-checks every call. A test backend with no executor has a resolver.
    fn slots_available(&self) -> Result<(), &'static str> { Ok(()) }
    /// The close's one placement walk: runs `resolve` with the walk's resolver, settle source, guest reader, store and
    /// mapping generation (every draw's bindings are resolved inside it), then ends it: the write set and the streamout
    /// proof (`end`), R-RES's `finish`, and its one commit (the settle of the copied ranges over `end`'s span, the
    /// re-read, the batch check). A refusal keeps R-RES's own name. A test backend with no executor runs nothing.
    /// `held` is the epoch `settle_open` gave at the bind, handed back for the draws' kept reads: the settle source of
    /// `SlotClose` answers for it, and for no other.
    fn slot_walk(&mut self, end: &SlotEnd<'_>, held: Option<HeldEpoch>, resolve: &mut dyn FnMut(SlotClose<'_>) -> Result<(), &'static str>) -> Result<(), &'static str> {
        let _ = (end, held, resolve);
        Ok(())
    }
    /// The settle source's epoch for the pass, taken at the bind before the pass's first guest read (the facts' build)
    /// and held until the close (`slot_walk`). None: this backend has no source to take one from, and an armed pass built
    /// without it refuses `slot_epoch_unopened`.
    fn settle_open(&mut self) -> Option<HeldEpoch> { None }
    /// Uploads the pass's packed SGPR words into the recording batch's ring (the part's one upload). A test backend
    /// has no ring.
    fn stage_sgpr(&mut self, words: &[u32]) -> Result<Uploaded, &'static str> { let _ = words; Ok(Uploaded::default()) }
    /// The position (batch, command-buffer uses) a native draw is recorded at, as the executor keeps it for its own
    /// last draw. None: the facts' own.
    fn draw_end(&self) -> Option<(u64, u64)> { None }
    /// After a published pass: the row-sampled readback of its depth image (a row outcome, never a refusal).
    fn readback(&mut self, target: &ProvenTarget) { let _ = target; }
    /// The generations a read has now (None: the image is gone).
    fn read_gen(&self, key: &ReadKey) -> Option<ReadGen>;
    /// The recording command buffer (Bk), if the executor records.
    fn cb(&self) -> Option<vk::CommandBuffer>;
    fn sgpr_free(&self) -> usize;
    fn room_batch(&mut self) -> Result<(), PassRefusal>;
    /// Ends the old core's open rendering before the suffix's leading barrier (`end_rendering_before_barrier`).
    fn leading_end(&mut self);
    /// Bk's batch number.
    fn batch(&self) -> u64;
    fn private(&self) -> bool;
    /// The proved record, in R-RES's types, with the claim and the target joined to it.
    fn record(&self, rec: prep::PassRecord<(), ()>, hold: Option<BackingHold>, target: ProvenTarget) -> Result<Self::Record, &'static str>;
    /// Records the suffix's End and its one global barrier, then checks the finish (`finish_native_depth`).
    fn finish(&self, cb: vk::CommandBuffer, rec: &Self::Record, close: CloseFacts) -> Result<Self::Done, &'static str>;
    /// `publish_native_depth`: accepted or refused; a refusal changes nothing the old core reads.
    fn publish(&self, rec: &Self::Record, done: &Self::Done) -> Result<(), &'static str>;
    /// After a published pass: invalidate the C3 graphics state, `rendering = None`.
    fn after_publish(&mut self);
    /// Puts the pass's settlement on the recording batch, when `batch` is still the batch recording (the batch the draws
    /// were recorded in). Err: it is not, and the settlement comes back unattached. A test backend keeps none.
    fn attach_issue(&mut self, batch: u64, issue: Box<dyn Settlement>) -> Result<(), Box<dyn Settlement>> { let _ = batch; Err(issue) }
}

/// What the producer side proves for one pass: its target, its draws' lowering and its spot input.
pub(in crate::gpu) trait Facts {
    /// The proven target of the backing claim (`images::ProvenTarget`).
    fn target(&self) -> Result<ProvenTarget, &'static str>;
    /// The disposition CAS of the claim.
    fn cas(&self) -> bool { true }
    /// Whether the seal shows a clear that the Begin fuses (setup accounting).
    fn clear_expected(&self) -> bool;
    /// The images a draw reads, at the draw (CP side).
    fn draw_reads(&mut self, ordinal: u32, at: u64) -> Result<Vec<ReadKey>, &'static str>;
    /// The register words the lowering will witness, per draw, as the CP file held them: the registers it needs.
    fn witness_regs(&self) -> &'static [u16];
    /// Whether any draw of the pass binds an image or a sampler, from the store's binding layout of its pair (the resolver's
    /// native source then has to exist at the bind). Strict: the default is yes. Err: the layout could not be read
    /// (`slot_layout_unread`); never assumed buffer-only.
    fn needs_native_source(&self) -> Result<bool, &'static str> { Ok(true) }
    /// The spot input at the close (borrowed: the events and consumers live in the facts).
    /// `admitted`: every packet kind of the interval, for the boundary's own admission check.
    fn spot_input<'a>(&'a self, draws: &[DrawRegs], admitted: &'a [PacketKind]) -> Result<prep::SpotInput<'a>, &'static str>;
    /// The lowering's witness words of draw `ordinal`: (context register, word). Compared with the CP's.
    fn lowered_witness(&self, ordinal: u32) -> Option<Vec<(u16, u32)>>;
    fn sgpr_need(&self) -> usize;
    /// The packed SGPR words of the pass (staged once, at the close).
    fn sgpr_words(&self) -> &[u32] { &[] }
    /// The images the draws sample (T# and its label), for the close's hazard check. Empty until `slots_committed`.
    fn sampled(&self) -> &[(Tsharp, u64)] { &[] }
    /// The close's resolve (inside `Backend::slot_walk`): every draw's kept bind reads settled, then every draw's index
    /// and resources resolved and the info words patched into the SGPR words. The answers wait for the commit.
    fn resolve_slots(&self, close: SlotClose<'_>) -> Result<(), &'static str> { let _ = close; Ok(()) }
    /// The source epoch the build was opened under, given up once for `Backend::slot_walk` (the close's settle source
    /// resumes it). None: the facts hold none (or it was given up already).
    fn settle_held(&self) -> Option<HeldEpoch> { None }
    /// After the one commit succeeded: fills `sampled` and makes the SGPR words final.
    fn slots_committed(&self) {}
    /// Makes the part from the staged upload: every draw's run pushed, before the draws are appended.
    fn start_part(&self, uploaded: Uploaded) -> Result<(), &'static str> { let _ = uploaded; Ok(()) }
    /// Fix 3: whether the record is clean enough to list a span from: `terminal_veto` and every member's `Draw.veto` Ok.
    /// Err: the veto's own name. A test's facts have no record and pass.
    fn span_gate(&self) -> Result<(), &'static str> { Ok(()) }
    /// The own list and the streamout proof over `span` (the packets from the bind to the last member), only after
    /// `span_gate`. A test's facts list nothing and prove nothing.
    fn own_span(&self, span: &[SpanPacket]) -> Result<span_own::OwnSpan, &'static str> { let _ = span; Ok(span_own::OwnSpan::unproven()) }
    /// F1: the copy of the register-pair table the packet at `at` loads: (table address, its words, the copied packet's
    /// header word). None: the pass holds no copy for that packet (`pair_load` vetoes a load with pairs then).
    fn pair_copy(&self, at: u64) -> Option<(u64, Vec<u32>, u32)> { let _ = at; None }
    /// F1: the live re-read of that table, once at the packet, against the copy. A difference is
    /// `clip_pair_changed_at_use`.
    fn pair_check(&self, at: u64, live: &[u32]) -> Result<(), &'static str> { let _ = (at, live); Ok(()) }
    /// Appends draw `ordinal` to the held list; its position. Infallible (everything was prepared).
    fn append(&self, cb: vk::CommandBuffer, ordinal: u64, cold: bool) -> prep::DrawPos;
    /// The seal's key (the 7B feed key).
    fn key(&self) -> sw_feed::PassKey;
    /// The key map's issue seals, once per pass at the close: every draw's seal and ticket, after the part is made and
    /// before the draws are recorded. Armed only (the key map's window), else nothing.
    fn seal_issues(&self) {}
    /// After the pass published and 7B's `commit_pass` returned `committed`: what waits for the recording batch's
    /// disposition. `draws` are the CP's own registers and place at each draw. The key map's attempts (each draw's
    /// seal compared with what the CP and the close saw) and 7B's credit (kept alive: its drop settles the registry's
    /// entry) go into one settlement, which runs at the batch's Submitted settle: the attempts publish first, then the
    /// credit's commit and `at` at every draw (`whole_feed::audit`). None: no attempt and no credit.
    fn settlement(&self, draws: &[DrawRegs], committed: bool, map_gen: u64) -> Option<Box<dyn Settlement>> {
        let _ = (draws, committed, map_gen);
        None
    }
    /// Whether the spot input's `feed_gen` (Absent: no storage-view depth feed can exist) still holds at the commit, asked on
    /// the CP thread right before the publish, since the answer is engine state that moves (`images::depth_copies_possible`).
    /// Err: `depth_feed_order_unproved`. A test's facts have no feed.
    fn feed_still_absent(&self) -> Result<(), &'static str> { Ok(()) }
    /// Any refusal of the pass, by name: the credit is withdrawn (it only adds refusals to 7B's own gate).
    fn withdraw(&self, why: &'static str) { let _ = why; }
    /// 7B's pre-commit check of the draw packet at `at` (`Credit::precheck`), asked by the CP at that draw's own issue and
    /// never earlier, before the close and `commit_pass`. Ok is never credit (`settlement`'s audit still asks `at` in full).
    /// Err: the refusal's own name, which refuses the pass. No credit (the key map off, a test): nothing to ask.
    fn precheck(&self, at: u64, map_gen: u64) -> Result<(), &'static str> { let _ = (at, map_gen); Ok(()) }
    /// The code hashes of each draw's shader pair (`spot_pair`'s input), read only when the window counts Spot fates. A
    /// draw's pair is proven here: the receipt's headers equal the program words the draw's SH state holds
    /// (`pair_programs`) and the store sealed them unchanged. `None`: a hash could not be read. No facts, no draw: empty.
    fn shader_pairs(&self) -> Vec<Option<(u64, Option<u64>)>> { Vec::new() }
}

/// Where facts come from: the live source or a test's.
pub(in crate::gpu) trait FactsSource {
    /// `inputs` builds the bind's inputs from the seal's capture (called at most once).
    fn facts(&self, win: &SealWindow, inputs: &mut dyn FnMut(Arc<seal::SpotPassCapture>) -> Result<BindInputs, &'static str>)
        -> Result<Box<dyn Facts>, &'static str>;
    /// `facts` with the settle source's epoch the backend took before the build's first guest read (`Backend::settle_open`).
    /// A source that reads no ordered guest words ignores it.
    fn facts_held(&self, win: &SealWindow, held: Option<HeldEpoch>, inputs: &mut dyn FnMut(Arc<seal::SpotPassCapture>) -> Result<BindInputs, &'static str>)
        -> Result<Box<dyn Facts>, &'static str>
    {
        let _ = held;
        self.facts(win, inputs)
    }
}

/// The live source: the seal must be closed (named refusals from the capture, one lookup the census counts), the bind's
/// inputs built over copies of the pass's words, and then `LiveFacts` joins the receipts, the record and the accepted
/// entry. Whatever is missing refuses by its own name (see `whole_facts`). Nothing is guessed.
pub(in crate::gpu) struct LiveSource;

impl FactsSource for LiveSource {
    fn facts(&self, win: &SealWindow, inputs: &mut dyn FnMut(Arc<seal::SpotPassCapture>) -> Result<BindInputs, &'static str>)
        -> Result<Box<dyn Facts>, &'static str>
    {
        self.facts_held(win, None, inputs)
    }

    fn facts_held(&self, win: &SealWindow, held: Option<HeldEpoch>, inputs: &mut dyn FnMut(Arc<seal::SpotPassCapture>) -> Result<BindInputs, &'static str>)
        -> Result<Box<dyn Facts>, &'static str>
    {
        let sealed = crate::gpu::native_pass::census::counted(win, seal::spot_pass(win.epoch, win.producer, win.bind_serial));
        let capture = sealed.map_err(seal::Refusal::name)?;
        let bound = inputs(Arc::clone(&capture))?;
        Ok(Box::new(super::whole_facts::LiveFacts::live(win, capture, bound, held)?))
    }
}

/// The bind's inputs on the live branch (the `Port::bind_inputs` of the CP): the record over copies of the pass's words
/// read at the bind, the producers being 7B's title side (`whole_feed::production`: a refusal of 7B's is given by its own
/// name, and what no producer gives yet refuses by the name of what is missing).
pub(in crate::gpu) fn live_inputs(win: &SealWindow, capture: Arc<seal::SpotPassCapture>, accepted: super::depth_pass::Accepted,
    read: &dyn Fn(u64) -> Option<u32>, map_gen: u64) -> Result<BindInputs, &'static str>
{
    super::whole_inputs::prewalk(win, capture, &super::whole_feed::production(accepted, read), accepted, read, map_gen)
}

// ---------------------------------------------------------------------------------------------
// The CP-side state

/// The CP's registers at one draw, for the witness compare: (register, word) over the facts' register list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct DrawRegs {
    pub ordinal: u32,
    pub at: u64,
    /// None: the CP's register file does not hold it (valid bit clear): a lowered witness never matches it.
    pub words: Vec<(u16, Option<u32>)>,
    /// Where the CP itself ran this draw packet (the key map's witness), or None when it cannot say.
    pub place: Option<Place>,
}

/// The CP's own place of a draw packet, as a draw key holds it: the submission, the entry and the indirect-buffer path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Place {
    pub sequence: u64,
    pub entry: u32,
    pub depth: u8,
    pub callers: [u64; PATH],
}

impl DrawRegs {
    /// The CP's word of context register `register` at this draw: None when the CP did not hold it (or the facts did not
    /// ask for it).
    pub(in crate::gpu) fn word(&self, register: u16) -> Option<u32> {
        self.words.iter().find(|(r, _)| *r == register).and_then(|(_, word)| *word)
    }
}

/// One open interval on the CP.
pub(in crate::gpu) struct Walk<S> {
    key: sw_feed::PassKey,
    id: u64,
    bind: u64,
    close: u64,
    state: S,
    hold: Option<BackingHold>,
    facts: Box<dyn Facts>,
    scan: Scan,
    draws: Vec<DrawRegs>,
    /// Dispatches suppressed so far (the scan's count must be met at the close).
    dispatches: u32,
    timing: Option<Timing>,
    /// A refusal the packets of the interval found (F1: a pair table that changed since the bind): the pass is refused at
    /// the next packet boundary and the interval replays from live memory.
    veto: Option<&'static str>,
    /// The batch the close recorded the draws in (the batch of the last draw's position), once recorded.
    recorded_in: Option<u64>,
}

/// The CP's whole-pass bookkeeping. `idle()` is true off and between passes: the CP checks it once per packet.
pub(in crate::gpu) struct WholeCp<S> {
    pending: Vec<SealWindow>,
    walk: Option<Box<Walk<S>>>,
    occurrence: u32,
}

// SAFETY: a walk (the backing hold, the facts) is made, used and ended inside one `Cp::run_body` call on the CP's own
// thread: `Cp` moves between threads only between runs, when `walk` is None and `pending` holds plain words. The hold's
// thread marker exists to stop it leaving the thread that claimed it, and it never does.
unsafe impl<S: Send> Send for WholeCp<S> {}

impl<S> Default for WholeCp<S> {
    fn default() -> Self { Self { pending: Vec::new(), walk: None, occurrence: 0 } }
}

/// What the CP does after `WholeCp::step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Step {
    /// Go on with the packet at the cursor as usual (suppression, if a pass is open, is `suppress`'s).
    Go,
    /// The pass published: the cursor continues at `at` (the close).
    Published,
    /// The pass was refused: go back to `at` (the bind) and run the interval once on the old core.
    Replay { at: u64 },
}

impl<S> WholeCp<S> {
    /// No pass is pending or open: the per-packet check.
    #[inline]
    pub(in crate::gpu) fn idle(&self) -> bool { self.walk.is_none() && self.pending.is_empty() }

    /// A pass is open: draws and dispatches are suppressed.
    #[inline]
    pub(in crate::gpu) fn open(&self) -> bool { self.walk.is_some() }

    /// A root buffer starts at `addr` (`size` dwords): finds the passes whose bind lies in it. Armed only.
    pub(in crate::gpu) fn enter(&mut self, addr: u64, size: u32) {
        if !armed() {
            if !self.idle() { self.clear(); }
            return;
        }
        let epoch = super::super::epoch();
        self.take_windows(|| seal::windows_in(epoch, addr, addr + 4 * u64::from(size)));
    }

    /// `enter`'s body over a lookup: the root buffer's windows, each returned once (the lookup removes what it returns).
    fn take_windows(&mut self, lookup: impl FnOnce() -> Vec<SealWindow>) {
        self.occurrence = 0;
        // (A window the last buffer's walk never reached is named, not forgotten.)
        for win in self.pending.drain(..) { spot_drop(win.epoch, win.producer, win.bind_serial, name::BIND_UNREACHED); }
        self.pending = lookup();
        spot_found(&self.pending);
        // (The windows are sorted by bind cursor; the CP meets them in order.)
        self.pending.reverse();
    }

    /// The next bind address of a pending pass, if any.
    pub(in crate::gpu) fn next_bind(&self) -> Option<u64> { self.pending.last().map(|w| w.bind) }

    /// The next pending pass is refused by `why` without being tried (the CP could not stop cleanly at its bind): counted and
    /// fated as a refusal at the bind is, and dropped from the pending list. Nothing when none is pending.
    pub(in crate::gpu) fn refuse_next(&mut self, why: &'static str) {
        let Some(win) = self.pending.pop() else { return };
        count_refusal(why);
        spot_fate(win.epoch, win.producer, win.bind_serial, why);
    }

    /// The open pass's close address.
    pub(in crate::gpu) fn close_at(&self) -> Option<u64> { self.walk.as_ref().map(|w| w.close) }

    /// Drops every pending and open pass without a replay (the CP is stopping).
    pub(in crate::gpu) fn clear(&mut self) { self.pending.clear(); self.walk = None; }

    /// The loop-top check at cursor `cur` (the packet about to be fetched), in a root buffer that ends at `end`.
    /// At a pending bind: admission, claim, open (a refusal counts and leaves the interval old). At the open pass's
    /// close: the close sequence. A buffer end with the pass open: `spot_pass_unclosed`, replay.
    pub(in crate::gpu) fn step<P: Port<State = S>>(&mut self, port: &mut P, source: &dyn FactsSource, cur: u64, end: u64, read: &dyn Fn(u64) -> Option<u32>) -> Step {
        if let Some(walk) = &self.walk {
            // A pair table that changed since the bind (F1): refused at once, the interval replays from live memory.
            if let Some(why) = walk.veto { return self.abort(port, why); }
            if cur == walk.close { return self.close(port, cur); }
            if cur >= end || cur > walk.close {
                return self.abort(port, name::UNCLOSED);
            }
            return Step::Go;
        }
        while let Some(win) = self.pending.last().copied() {
            if win.bind < cur {
                self.pending.pop();
                spot_drop(win.epoch, win.producer, win.bind_serial, name::BIND_PASSED);
                continue;
            }
            if win.bind != cur { break; }
            self.pending.pop();
            self.occurrence += 1;
            if let Some(why) = self.bind(port, source, &win, read) {
                count_refusal(why);
                spot_fate(win.epoch, win.producer, win.bind_serial, why);
            }
            break;
        }
        Step::Go
    }

    /// The bind (0xa12ed1 -> 0x912080): serial CP, scan and admission over the sealed window, facts, the backing
    /// claim, the executor's pass, the register snapshot. A refusal returns its name, and nothing is suppressed.
    fn bind<P: Port<State = S>>(&mut self, port: &mut P, source: &dyn FactsSource, win: &SealWindow, read: &dyn Fn(u64) -> Option<u32>) -> Option<&'static str> {
        let (buffer, submission) = port.place();
        let mut timing = Timing::begin(win, buffer, submission, self.occurrence);
        let mut kept: Option<Box<dyn Facts>> = None;
        let result = (|| -> Result<Box<Walk<S>>, &'static str> {
            port.serial()?;
            let scan = scan_interval(read, win.bind, win.close);
            // (Counted before the admission: a LOAD other than the exact context pair load is `Unread`, which admission
            // refuses, so a span with one would otherwise never be counted.)
            count_span_writers(&scan);
            admit(&scan)?;
            // The inputs (F1) are built inside the facts, from the seal's one capture: the command words and every pair
            // table are copied here, at the bind, the record is built over the copies.
            let accepted = port.accepted(win.epoch);
            // The source's epoch, taken here: before the facts' build reads the first guest word of any draw, and held to
            // the close (`slot_walk`).
            let held = port.backend().and_then(|be| be.settle_open());
            // (Kept outside this closure: a refusal after the facts exist withdraws their credit by name before it drops.)
            let facts: &dyn Facts = &**kept.insert(source.facts_held(win, held, &mut |capture| {
                let accepted = accepted.ok_or(name::INPUTS)?;
                live_inputs(win, capture, accepted, read, crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire))
            })?);
            // (Count only: the pass's shader pair class, for `SPOT_FATE_PAIR`. Nothing runs unless the window counts.)
            if spot_counting(win.epoch) { spot_pair(win.epoch, win.producer, win.bind_serial, &facts.shader_pairs()); }
            // Only the registers valid at the bind (the CP sets some of them later, inside the interval). The per-draw
            // compare at each draw and the strict compare at the close stay: a register the CP did not hold then is a
            // `witness_mismatch`.
            let regs: Vec<(u32, u32)> = facts.witness_regs().iter().filter_map(|&r| port.ctx(u32::from(r)).map(|w| (u32::from(r), w))).collect();
            let state = port.save();
            let open = u32::try_from(win.bind).unwrap_or(u32::MAX);
            let close = u32::try_from(win.close).unwrap_or(u32::MAX);
            let clear = facts.clear_expected();
            if let Some(t) = &mut timing { t.expect(clear); }
            let be = port.backend().ok_or(name::NOT_SERIAL)?;
            // The close's resolver cannot answer an image or a sampler (R-RES has no native source yet): a pass that binds one
            // is refused here, by its name, so the interval runs old, never opened, claimed or suppressed (the close
            // re-checks every call). A pass whose layout binds neither skips the check; an unread layout refuses by its own name.
            if facts.needs_native_source()? { be.slots_available()?; }
            // The Begin (or fused BeginClear) setup operation: the backing claim and the executor's pass.
            let phase = if clear { SetupPhase::BeginClear } else { SetupPhase::Begin };
            let opened = bracket(&mut timing, phase, || {
                let hold = be.claim(facts)?;
                be.pass_open(win.bind_serial, open, close, regs).map_err(PassRefusal::name)?;
                Ok::<_, &'static str>(hold)
            })?;
            let key = facts.key();
            Ok(Box::new(Walk { key, id: win.bind_serial, bind: win.bind, close: win.close, state, hold: opened,
                facts: kept.take().expect("the facts were just made"), scan, draws: Vec::new(), dispatches: 0, timing: None, veto: None,
                recorded_in: None }))
        })();
        match result {
            Ok(mut walk) => {
                count_open();
                walk.timing = timing.take();
                self.walk = Some(walk);
                None
            }
            Err(why) => {
                // A refusal after the facts were made: the credit is withdrawn and 7B told by name before the entry settles
                // (the drop of the facts), or its readers would see `pass_uncommitted`.
                if let Some(facts) = kept.take() {
                    facts.withdraw(why);
                    sw_feed::retire_pass(facts.key(), Some(why));
                }
                if let Some(t) = timing { t.refused(); }
                Some(why)
            }
        }
    }

    /// A draw packet inside the open pass: not executed. Its CP register words and its reads go to the walk, and its
    /// witness (the read generations) to the executor's pass. Returns false when no pass is open (execute as usual).
    pub(in crate::gpu) fn suppress_draw<P: Port<State = S>>(&mut self, port: &mut P, at: u64) -> bool {
        let Some(walk) = self.walk.as_mut() else { return false };
        let ordinal = walk.draws.len() as u32;
        let words: Vec<(u16, Option<u32>)> = walk.facts.witness_regs().iter().map(|&r| (r, port.ctx(u32::from(r)))).collect();
        // The CP's own place of the packet (the key map's witness): its submission and entry, and the indirect-buffer path.
        let place = port.accepted(walk.key.epoch).zip(port.ib_path())
            .map(|(accepted, (depth, callers))| Place { sequence: accepted.submission, entry: accepted.entry, depth, callers });
        walk.draws.push(DrawRegs { ordinal, at, words, place });
        // 7B's credit is prechecked here, at this draw's own CP issue and never earlier (its reread advances cursors `at`
        // relies on), before the close and `commit_pass`. Ok is never credit: the audit at the Submitted settle still asks
        // `at` in full. A refusal (its own name) is the pass's: the next packet boundary withdraws the credit, retires the
        // pass and replays, as every other veto does. The first veto stays, so a later draw asks nothing.
        if walk.veto.is_none() {
            if let Err(why) = walk.facts.precheck(at, crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire)) { walk.veto = Some(why); }
        }
        let reads = walk.facts.draw_reads(ordinal, at);
        let Some(be) = port.backend() else { return true };
        match reads {
            Ok(keys) => {
                let reads = keys.into_iter().filter_map(|k| be.read_gen(&k).map(|g| (k, g))).collect::<Vec<_>>();
                be.pass_witness(DrawWitness { ordinal, reads });
            }
            // Strict: an unread read set vetoes; the close refuses by this reason.
            Err(_) => be.pass_veto(PassRefusal::ReadSetChanged),
        }
        true
    }

    /// A register-pair load packet at `at` (CP opcode `opcode`, table `table`, `count` pairs) inside an open pass (F1): the
    /// pass's copy of the table, which the CP sets its registers from, after one live re-read compared with the copy.
    /// None: no pass is open (nothing is checked), or the CP loads from live memory, which vetoes the pass (the replay
    /// loads live too) unless the load has no pairs:
    /// - no copy for the packet and `count` above zero: `clip_pair_uncopied_at_use`;
    /// - the CP's opcode is not LOAD_CONTEXT_REG_INDEX, or differs from the copied packet's own opcode, or the table
    ///   address or count differs, or the live table differs: `clip_pair_changed_at_use`.
    pub(in crate::gpu) fn pair_load(&mut self, at: u64, opcode: u32, table: u64, count: u32, read: &dyn Fn(u64) -> Option<u32>) -> Option<Vec<u32>> {
        let walk = self.walk.as_mut()?;
        let changed = super::depth_pass::Refusal::PairChanged.name();
        let Some((copied, words, header)) = walk.facts.pair_copy(at) else {
            if count > 0 { walk.veto.get_or_insert(name::PAIR_UNCOPIED); }
            return None;
        };
        if opcode != op::LOAD_CONTEXT_REG_INDEX || (header >> 8) & 0xFF != opcode || copied != table || words.len() != 2 * count as usize {
            walk.veto.get_or_insert(changed);
            return None;
        }
        let checked = match super::whole_inputs::live_table(read, table, count) {
            Some(live) => walk.facts.pair_check(at, &live),
            None => Err(changed),
        };
        match checked {
            Ok(()) => Some(words),
            Err(why) => { walk.veto.get_or_insert(why); None }
        }
    }

    /// A packet the interval may not run (`dispatch`): suppressed too; only counts. False when no pass is open.
    pub(in crate::gpu) fn suppress_dispatch(&mut self) -> bool {
        let Some(walk) = self.walk.as_mut() else { return false };
        walk.dispatches += 1;
        true
    }

    /// The close (fade return 0xa130c1).
    fn close<P: Port<State = S>>(&mut self, port: &mut P, _at: u64) -> Step {
        let mut walk = self.walk.take().unwrap();
        let pass = walk.timing.as_ref().map(|t| t.pass);
        match close_pass(port, &mut walk) {
            Ok(()) => {
                count_published();
                spot_fate(walk.key.epoch, walk.key.producer, walk.key.bind_serial, name::PUBLISHED);
                if let Ok(t) = walk.facts.target() {
                    let k = t.key;
                    note_slice(Slice { pass, seq: flightrec::accepted_sequence(), key: (k.base, k.format.as_raw(), k.width, k.height, k.layers),
                        mip: t.mip, layer: t.layer, draws: walk.draws.len() as u32 });
                }
                // After publish only: 7B may credit the clip. Same thread, before the next packet.
                let committed = sw_feed::commit_pass(walk.key);
                // 7B's credit is committed and asked at every draw only at the recording batch's Submitted settle, after the
                // key map's records are published (the draws' own records have to be final before the audit reads them): the
                // credit and the attempts go on that batch. A refusal of the audit arrives after the publish: it withdraws the
                // credit and the registry's entry and is counted, but the published image stays (it cannot be taken back).
                Self::hand_over(port, &mut walk, committed);
                Step::Published
            }
            Err(why) => Self::refuse(port, walk, why),
        }
    }

    /// The published pass's settlement (the key map's attempts and 7B's credit) goes on the batch the draws were recorded
    /// in. If that batch is no longer the one recording, or there is no executor, nothing was or will be published and the
    /// pass is withdrawn by `pass_issue_batch_changed`.
    fn hand_over<P: Port<State = S>>(port: &mut P, walk: &mut Walk<S>, committed: bool) {
        let map_gen = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let Some(issue) = walk.facts.settlement(&walk.draws, committed, map_gen) else { return };
        let issue = match (port.backend(), walk.recorded_in) {
            (Some(be), Some(batch)) if be.batch() == batch => be.attach_issue(batch, issue).err(),
            _ => Some(issue),
        };
        if let Some(issue) = issue { issue.refuse(name::ISSUE_BATCH); }
    }

    /// A refusal while the pass is open before its close (the buffer ended, the CP changed): replay.
    fn abort<P: Port<State = S>>(&mut self, port: &mut P, why: &'static str) -> Step {
        let walk = self.walk.take().unwrap();
        Self::refuse(port, walk, why)
    }

    /// The refusal path of an open pass: the executor's pass and any native suffix are gone, 7B is told, the CP's
    /// registers go back to the bind and the interval runs once on the old core.
    fn refuse<P: Port<State = S>>(port: &mut P, mut walk: Box<Walk<S>>, why: &'static str) -> Step {
        count_refusal(why);
        spot_fate(walk.key.epoch, walk.key.producer, walk.key.bind_serial, name::REPLAYED);
        if let Some(be) = port.backend() { be.pass_drop(PassRefusal::NotOpen); }
        walk.facts.withdraw(why);
        sw_feed::retire_pass(walk.key, Some(why));
        if let Some(t) = walk.timing.take() { t.refused(); }
        port.restore(&walk.state);
        count_replay();
        Step::Replay { at: walk.bind }
    }

    /// The CP leaves the buffer (an error, a stop) with the pass open: nothing replays, the pass is dropped.
    pub(in crate::gpu) fn abandon<P: Port<State = S>>(&mut self, port: &mut P) {
        let Some(mut walk) = self.walk.take() else { return };
        count_refusal(name::CP_CHANGED);
        spot_fate(walk.key.epoch, walk.key.producer, walk.key.bind_serial, name::CP_CHANGED);
        if let Some(be) = port.backend() { be.pass_drop(PassRefusal::NotOpen); }
        walk.facts.withdraw(name::CP_CHANGED);
        sw_feed::retire_pass(walk.key, Some(name::CP_CHANGED));
        if let Some(t) = walk.timing.take() { t.refused(); }
    }
}

// ---------------------------------------------------------------------------------------------
// The close

/// Closes the walk's pass natively. Ok: published (the image is the executor's, the CP goes on at the close). Err: the
/// refusal's name; the native suffix is truncated, nothing the old core reads changed, the caller replays.
pub(in crate::gpu) fn close_pass<P: Port>(port: &mut P, walk: &mut Walk<P::State>) -> Result<(), &'static str> {
    port.serial().map_err(|_| name::CP_CHANGED)?;
    let id = walk.id;
    let mut timing = walk.timing.take();
    let result = close_inner(port, walk, id, &mut timing);
    match (&result, timing) {
        (Ok(()), Some(t)) => t.owned(walk.draws.len() as u32),
        // A refusal's timing goes back to the walk; `refuse` reports it.
        (Err(_), t) => walk.timing = t,
        _ => {}
    }
    result
}

fn close_inner<P: Port>(port: &mut P, walk: &mut Walk<P::State>, id: u64, timing: &mut Option<Timing>) -> Result<(), &'static str> {
    let be = port.backend().ok_or(name::NOT_SERIAL)?;
    if let Some(t) = timing { t.start(); }

    // 1. The executor's pass, then the read set (F3) and the witnesses (the hazards (F2) follow the slot walk).
    let t0 = tick(timing);
    let open = be.pass_take(id).map_err(PassRefusal::name)?;
    let facts_ref: &dyn Facts = &*walk.facts;
    let target = facts_ref.target()?;
    let mut keys = vec![target.key];
    keys.extend(open.draws().iter().flat_map(|d| d.reads.iter().map(|(k, _)| open_pass::pass_ops::key_of(k))));
    // (The hazard check runs after the slot walk: its sampled list is the walk's answer.)
    open.check_read_set(|k| be.read_gen(k)).map_err(PassRefusal::name)?;
    if walk.draws.len() as u32 != walk.scan.draws || open.draws().len() != walk.draws.len() {
        return Err(name::DRAW_COUNT);
    }
    // The walk met every packet the scan admitted: a dispatch more or fewer is a walk the replay could not repeat.
    if walk.dispatches != walk.scan.dispatches { return Err(name::UNSUPPRESSIBLE); }
    for d in &walk.draws {
        let lowered = facts_ref.lowered_witness(d.ordinal).ok_or(name::READS_UNREAD)?;
        // Strict: every lowered word must be one the CP held at the draw, equal. A register the CP did not hold
        // is a mismatch; the CP file only vetoes, it never supplies a value.
        if lowered.iter().any(|(r, w)| d.words.iter().find(|(x, _)| x == r).is_none_or(|(_, x)| *x != Some(*w))) {
            return Err(PassRefusal::WitnessMismatch.name());
        }
    }

    // 2. The proof: prepare, room probe (a short batch ends once with "native pass room"), close-time resolve.
    #[cfg(not(test))]
    let prepared: Option<PreparedSpot<'_>> = prep::prepare_spot(|| facts_ref.spot_input(&walk.draws, &walk.scan.kinds))?;
    #[cfg(test)]
    let prepared: Option<PreparedSpot<'_>> = prep::prepare_spot_armed(|| facts_ref.spot_input(&walk.draws, &walk.scan.kinds))?;
    let Some(PreparedSpot { plan, handback }) = prepared else { return Err("backing_unarmed") };
    let sgpr = |be: &P::B, need| SgprRoom { need, free: be.sgpr_free() };
    let mut cb = be.cb().ok_or(name::NO_CB)?;
    let mut room_ends = 0u64;
    if let Err(short) = plan.probe_room(cb, sgpr(be, facts_ref.sgpr_need())) {
        if short != "sgpr_room_short" && short != "defer_room_short" { return Err(short); }
        be.room_batch().map_err(PassRefusal::name)?;
        room_ends = 1;
        cb = be.cb().ok_or(name::NO_CB)?;
        plan.probe_room(cb, sgpr(be, facts_ref.sgpr_need()))?;
    }
    note(timing, C2Phase::Preflight, t0);

    // 3. The close-time resolve (F1): after the backing recheck, the attachment's handles are looked up.
    let t0 = tick(timing);
    let hold = walk.hold.take();
    let window = PassWindow::open();
    let rendering = window.close(
        || be_recheck(&hold),
        |entry| plan.resolve(entry, |_| be_attachment(&hold)),
    )?;
    note(timing, C2Phase::Resolve, t0);

    // 4. The suffix: the leading end of the old rendering, reserve, hold, the draws, the close.
    // The batch ends the executor noted inside the interval (`submit_for`'s why-hook): only boundary ends pass, and a
    // batch that began inside with no end noted means the hook missed it.
    let ends = open.ends();
    let ends_boundary = if open.batches() > 1 { ends.any() && ends.boundary_only() } else { ends.boundary_only() };
    let window_facts = WindowFacts {
        batch_end_unproved: if ends_boundary { Fact::Absent } else { Fact::Unproved("a batch ended inside the interval") },
        closing_private: if be.private() { Fact::Yes } else { Fact::Absent },
        seal_wait_signal_or_submit: if walk.scan.wait_signal { Fact::Yes } else { Fact::Absent },
        flush_serves_wait: if ends_boundary { Fact::Absent } else { Fact::Unproved("a mid-pass batch end is not proved a boundary one") },
    };
    // The close's walk end (the write set and the span are the bind's facts and the scan's words, built before anything is
    // recorded): the target's depth, stencil and HTILE ranges, the packets from the bind to the last member draw, the own
    // list inside it, and the streamout proof from the record's register words. The span and the own list are built only
    // when the record is clean (fix 3: its veto, by its own name, refuses otherwise) and every owned packet and pair table
    // is protected (fix 4: `own_unprotected`).
    let members: Vec<u64> = walk.draws.iter().map(|d| d.at).collect();
    let gate = facts_ref.span_gate();
    let listed: &[SpanPacket] = if gate.is_ok() { span_packets(&walk.scan.packets, &members) } else { &[] };
    let spanned = gate.and_then(|()| facts_ref.own_span(listed));
    let (packets, own, streamout, refused) = match spanned {
        Ok(span) => (listed, span.own, span.streamout, Ok(())),
        Err(why) => (&[][..], Vec::new(), Err(super::close_resolver::STREAMOUT_UNPROVEN), Err(why)),
    };
    let end = SlotEnd {
        packets, members: &members, own: &own, written: super::close_resolver::write_set(&target), streamout, refused,
    };
    // (What the boundary proof predicted for the last draw, before the draws exist: the real one is compared after the append.)
    let predicted = handback.last_draw;
    let record = be.record(handback, hold, target)?;
    // The slot bindings (fix 12), after the record and the backing recheck and before anything is uploaded or recorded:
    // one walk resolves every draw, one commit, the sampled list is filled, then the hazard check over it (F2).
    let t0 = tick(timing);
    be.slot_walk(&end, facts_ref.settle_held(), &mut |close| facts_ref.resolve_slots(close))?;
    facts_ref.slots_committed();
    be.hazards(facts_ref.sampled(), &mut keys).map_err(PassRefusal::name)?;
    note(timing, C2Phase::Bindings, t0);
    // The part: one upload of the packed SGPR words, then every draw's run pushed (before any recording).
    let uploaded = be.stage_sgpr(facts_ref.sgpr_words())?;
    facts_ref.start_part(uploaded)?;
    // The key map's issue seals (armed only): every draw's seal and ticket, before anything is recorded.
    facts_ref.seal_issues();
    let t0 = tick(timing);
    be.leading_end();
    let room = rendering.reserve_spot(cb)?;
    let held = rendering.hold_spot(room)?;
    let finished = held.record_spot_draws(|cb, ordinal, cold| {
        let pos = facts_ref.append(cb, ordinal, cold);
        // The position as the executor keeps it for its own draws, when the backend knows it.
        be.draw_end().map_or(pos, |(batch, uses)| prep::DrawPos { batch, uses })
    });
    let mut setup = 0u64;
    let mut last_batch = None;
    let done = finished.finish_spot(|cb, suffix| {
        last_batch = Some(suffix.last_draw.batch);
        // The spot input ran before the append, so its last draw is a prediction: the position the append gave the last draw
        // must be the one the boundary proof named, or the boundary is not proved (never a position made to agree).
        if predicted != prep::Proved::Yes(suffix.last_draw) { return Err(name::BOUNDARY_UNPROVED); }
        let begin = suffix.facts.begin;
        let area = begin.map_or((0, 0), |b| (b.area.extent.width, b.area.extent.height));
        let close = CloseFacts { view: begin.map(|b| b.view), area, last_draw: (suffix.last_draw.batch, suffix.last_draw.uses),
            window: window_facts, room_batch_ends: room_ends };
        // The close's setup operation: the suffix's End and its one barrier, then the finish checks.
        let (ticks, done) = bracket_ticks(timing, SetupPhase::Close, || be.finish(cb, &record, close));
        setup += ticks;
        done
    })?;
    note_less(timing, C2Phase::Issue, t0, setup);

    let t0 = tick(timing);
    // The commit: the feed that `feed_gen` proved absent is asked again here (engine state moves between the spot input and now).
    done.publish_spot(|d| { facts_ref.feed_still_absent()?; be.publish(&record, d) })?;
    // (The batch the draws sit in: the settlement goes on that batch only.)
    walk.recorded_in = last_batch;
    be.after_publish();
    // The row-sampled readback of the published depth image (a row outcome, never a refusal; off, no pass publishes).
    if let Ok(target) = facts_ref.target() { be.readback(&target); }
    note(timing, C2Phase::Close, t0);
    Ok(())
}

/// The packets from the part's open (the first scanned packet, the bind) to its last member draw, for the settle's
/// `Span::Packets`. `members` are the draws' packet addresses in execution order, met in that order in `packets`. A member
/// the scan did not meet (or no member at all) leaves nothing to list: empty, never a guess.
fn span_packets<'a>(packets: &'a [SpanPacket], members: &[u64]) -> &'a [SpanPacket] {
    let mut next = 0;
    for &member in members {
        let Some(found) = packets.get(next..).and_then(|rest| rest.iter().position(|p| p.at == member)) else { return &[] };
        next += found + 1;
    }
    if members.is_empty() { &[] } else { &packets[..next] }
}

fn be_recheck(hold: &Option<BackingHold>) -> Result<(), &'static str> {
    match hold {
        Some(hold) => crate::gpu::images::backing_check_try(hold.stamp()).map_err(|why| why.name()),
        // A test backend holds nothing; the live backend never returns no hold.
        None => Ok(()),
    }
}

fn be_attachment(hold: &Option<BackingHold>) -> Result<prep::ResolvedAttachment, &'static str> {
    use ash::vk::Handle;
    match hold {
        Some(hold) => {
            let s = hold.stamp();
            Ok(prep::ResolvedAttachment { view: s.view, image: s.image })
        }
        None => Ok(prep::ResolvedAttachment { view: vk::ImageView::from_raw(5), image: vk::Image::from_raw(6) }),
    }
}

impl<S> Walk<S> {
    fn price_armed(&self) -> bool { self.timing.is_some() }
}

// ---------------------------------------------------------------------------------------------
// The executor's backend

/// The proved record in R-RES's types (`handback::PassRecord`): the same shape field by field, with the hold and the
/// target the claim joined to it. Absent and Unproved carry over unchanged.
fn to_handback(rec: prep::PassRecord<(), ()>, hold: BackingHold, target: ProvenTarget) -> hb::PassRecord {
    use prep::Proved as P;
    fn pv<T, U>(p: P<T>, f: impl FnOnce(T) -> U) -> hb::Proved<U> {
        match p { P::Yes(v) => hb::Proved::Yes(f(v)), P::Absent => hb::Proved::Absent, P::Unproved(why) => hb::Proved::Unproved(why) }
    }
    let unit = |p: P<()>| pv(p, |()| ());
    let pos = |d: prep::DrawPos| hb::DrawPos { batch: d.batch, uses: d.uses };
    let ops = |o: prep::AspectOps| hb::AspectOps { load: o.load, store: o.store, written: o.written, preserved_input: unit(o.preserved_input) };
    let prep::PassRecord { area, layers, samples, resolve, depth, stencil, setup_clear, htile, last_draw, consumers,
        feed_gen, guest_writes, .. } = rec;
    hb::PassRecord {
        hold, target,
        area: pv(area, |a| a), layers: pv(layers, |l| l), samples: pv(samples, |s| s),
        resolve: pv(resolve, |r| hb::ResolveTarget { key: r.key }),
        depth: pv(depth, ops), stencil: pv(stencil, ops),
        setup_clear: pv(setup_clear, |c| hb::ClearCapture {
            pass_id: c.pass_id,
            fills: c.fills.into_iter().map(|f| hb::FillPos { base: f.base, len: f.len, word: f.word }).collect(),
            complete: c.complete, value: hb::ClearValue(c.value.0), aspects: c.aspects, layers: c.layers, owner_key: c.owner_key,
        }),
        htile: pv(htile, |h| hb::HtileState { base: h.base, owner: h.owner, clear_words: h.clear_words, bind_frame: h.bind_frame }),
        last_draw: pv(last_draw, pos),
        consumers: pv(consumers, |cs| cs.into_iter().map(|c| hb::Consumer {
            aspect: c.aspect, queue: c.queue, pos: pos(c.pos), writes: c.writes, submit_after: unit(c.submit_after),
        }).collect()),
        feed_gen: pv(feed_gen, |g| g),
        guest_writes: pv(guest_writes, |ws| ws.into_iter().map(|w| hb::GuestRange { base: w.base, len: w.len }).collect()),
    }
}

/// The close's one walk in the executor: `resolve` runs with the resolver, the settle source of this executor, a fresh
/// guest reader and the live store; then the walk ends (`close_resolver::finish`: the write set, the streamout proof,
/// R-RES's `finish`) and its answers are committed once: the settle of the copied ranges over `end`'s span, the re-read
/// of them, the batch check. Any refusal drops every answer and keeps R-RES's name.
fn close_walk(exec: &Exec, end: &SlotEnd<'_>, held: Option<HeldEpoch>, resolve: &mut dyn FnMut(SlotClose<'_>) -> Result<(), &'static str>) -> Result<(), &'static str> {
    use crate::gpu::native_pass::{direct::bindings::Guest, rres_settle::{CopySettle, CopySpan, RresSettle}, rres_slot};
    // No span could be listed (the record's veto, or an unprotected own packet): refused by that name before anything is
    // reserved or resolved.
    end.refused?;
    let mut arena = exec.rres_arena()?;
    // The resolver reads the guest through its own reader: the same mapping generation as the walk's, taken at the same
    // moment (a generation that moved between the two refuses `rres_copy_generation`).
    let mut resolver_guest = Guest::new();
    // The span from the part's open to its last member. None listed: `Unread`, and the settle of the copied ranges refuses
    // by its own name (`rres_settle_span_unlisted`).
    let span = if end.packets.is_empty() { Span::Unread } else { Span::Packets { packets: end.packets, members: end.members } };
    // The copied ranges' settle is its own (the draws' kept-words settle takes its epoch each time): its epoch is taken
    // here, before the resolver exists and so before the first copy (`CopySettle::begin`), and the stamp it hands back goes
    // to the resolver and returns through the close to `settle_copied`, which refuses any other.
    let (copy_settle, stamp) = CopySettle::begin(exec.settle_source());
    let mut resolver = super::close_resolver::native(&mut arena, &mut resolver_guest, stamp);
    {
        let mut guest = Guest::new();
        // The draws' kept reads are answered against the epoch the bind took before its first read (`Backend::settle_open`,
        // held in the facts): the adapter resumes that epoch and takes no new one. None held: it holds nothing, and a
        // settle against it refuses `epoch_stale`.
        let mut settle = match held {
            Some(held) => RresSettle::resume(exec.settle_source(), span, held),
            None => RresSettle::with_span(exec.settle_source(), span),
        };
        resolve(SlotClose {
            resolver: &mut resolver, settle: &mut settle, guest: &mut guest, store: &crate::gpu::native_pass::direct::depth_slots::LiveStore,
            map_gen: crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire),
            written: end.written.as_deref().map_err(|why| *why),
        })?;
    }
    // The resolver ends here (its arena and guest borrows with it); the answers are held until the commit.
    let closing = super::close_resolver::finish(resolver, end)?;
    // The copied ranges are settled over the own-packet span: every packet listed, the owned ones by exact address and
    // role. No span listed: `Unread`, and the settle refuses by its own name (`rres_settle_span_unlisted`).
    let own: Vec<_> = end.own.iter().map(span_own::OwnPacket::rres).collect();
    let copy_span = if end.packets.is_empty() { CopySpan::Unread } else { CopySpan::Own { packets: end.packets, own: &own } };
    super::close_resolver::commit(
        closing,
        |copied| copy_settle.settle_copied(copied, copy_span),
        |copied| rres_slot::reread(copied, &arena, &mut resolver_guest),
        || arena.check_current(exec),
    )
}

fn window_fact(f: Fact) -> hb::Proved<()> {
    match f { Fact::Absent => hb::Proved::Absent, Fact::Yes => hb::Proved::Yes(()), Fact::Unproved(why) => hb::Proved::Unproved(why) }
}

impl Backend for Exec {
    type Record = hb::PassRecord;
    type Done = hb::FinishedDepth;

    fn pass_open(&mut self, id: u64, open: u32, close: u32, regs: Vec<(u32, u32)>) -> Result<(), PassRefusal> {
        Exec::pass_open(self, id, open, close, regs)
    }
    fn pass_take(&mut self, id: u64) -> Result<OpenPass, PassRefusal> { Exec::pass_take(self, id) }
    fn pass_drop(&mut self, why: PassRefusal) -> Option<u64> { Exec::pass_drop(self, why) }
    fn pass_veto(&mut self, why: PassRefusal) { Exec::pass_veto(self, why) }
    fn pass_witness(&mut self, w: DrawWitness) { Exec::pass_witness(self, w) }
    fn claim(&mut self, facts: &dyn Facts) -> Result<Option<BackingHold>, &'static str> {
        let target = facts.target()?;
        match self.pass_claim(&target, || facts.cas())? {
            Some(hold) => Ok(Some(hold)),
            None => Err(name::CLAIM_LOST),
        }
    }
    fn hazards(&self, sampled: &[(Tsharp, u64)], keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal> { self.pass_close_hazards_sampled(sampled, keys) }
    fn slots_available(&self) -> Result<(), &'static str> { super::close_resolver::available().map_err(|refusal| refusal.0) }
    fn settle_open(&mut self) -> Option<HeldEpoch> {
        use crate::gpu::native_pass::rres_settle::RresSettle;
        Some(RresSettle::new(self.settle_source()).hold())
    }
    fn slot_walk(&mut self, end: &SlotEnd<'_>, held: Option<HeldEpoch>, resolve: &mut dyn FnMut(SlotClose<'_>) -> Result<(), &'static str>) -> Result<(), &'static str> {
        // R-RES's resolver (`RresSlots`, behind `CloseSlots`) over this pass's upload arena and a guest reader: its names
        // pass through, and so does the arena's own refusal. It answers an index (the draw's own args) and a plain vertex
        // buffer; an image or sampler still refuses `rres_native_source_missing`.
        close_walk(self, end, held, resolve)
    }
    fn stage_sgpr(&mut self, words: &[u32]) -> Result<Uploaded, &'static str> { self.stage_c2w_sgpr(words).map_err(|why| why.name()) }
    fn draw_end(&self) -> Option<(u64, u64)> { Some(self.pass_draw_end()) }
    fn readback(&mut self, target: &ProvenTarget) { let _ = self.pass_readback(target); }
    fn read_gen(&self, key: &ReadKey) -> Option<ReadGen> { open_pass::pass_ops::read_gen_now(key) }
    fn cb(&self) -> Option<vk::CommandBuffer> { self.pass_cb() }
    fn sgpr_free(&self) -> usize { self.pass_sgpr_free() }
    fn room_batch(&mut self) -> Result<(), PassRefusal> { self.pass_room_batch() }
    fn leading_end(&mut self) { self.pass_leading_end(); }
    fn batch(&self) -> u64 { self.pass_batch() }
    fn private(&self) -> bool { self.pass_private() }
    fn record(&self, rec: prep::PassRecord<(), ()>, hold: Option<BackingHold>, target: ProvenTarget) -> Result<Self::Record, &'static str> {
        let hold = hold.ok_or("backing_unarmed")?;
        Ok(to_handback(rec, hold, target))
    }
    fn finish(&self, cb: vk::CommandBuffer, rec: &Self::Record, close: CloseFacts) -> Result<Self::Done, &'static str> {
        // The suffix's own End and its one global barrier (`NATIVE_DEPTH_CLOSE_BUDGET`), recorded in the held list.
        let ctx = crate::gpu::vk::try_ctx().ok_or("pass_no_device")?;
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let memory = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        unsafe {
            ctx.device.cmd_end_rendering(cb);
            ctx.device.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[memory], &[], &[]);
        }
        let key = rec.target.key;
        let stamp = rec.hold.stamp();
        let extent = (key.width.checked_shr(rec.target.mip).unwrap_or(0).max(1), key.height.checked_shr(rec.target.mip).unwrap_or(0).max(1));
        let input = CloseInput {
            depth: close.view.map(|view| hb::RenderedDepth { key, image: stamp.image, view, width: extent.0, height: extent.1 }),
            area: close.area,
            last_draw: hb::DrawPos { batch: close.last_draw.0, uses: close.last_draw.1 },
            window: hb::Window {
                batch_end_unproved: window_fact(close.window.batch_end_unproved),
                closing_private: window_fact(close.window.closing_private),
                seal_wait_signal_or_submit: window_fact(close.window.seal_wait_signal_or_submit),
                flush_serves_wait: window_fact(close.window.flush_serves_wait),
            },
            room_batch_ends: close.room_batch_ends,
        };
        self.finish_native_depth(rec, &input).map_err(hb::HandbackRefusal::name)
    }
    fn publish(&self, rec: &Self::Record, done: &Self::Done) -> Result<(), &'static str> {
        self.publish_native_depth(rec, done).map_err(hb::HandbackRefusal::name)
    }
    fn after_publish(&mut self) { self.pass_after_publish(); }
    fn attach_issue(&mut self, batch: u64, issue: Box<dyn Settlement>) -> Result<(), Box<dyn Settlement>> { self.pass_attach_issue(batch, issue) }
}

// ---------------------------------------------------------------------------------------------
// Timers (c2wm2: wholepass setup brackets, the C2 price)

/// The pass's timing on the issuing CP: the window's writer, the pass id, the setup it declared and the C2 phases.
/// Exists only in an armed native whole-pass window; nothing here runs otherwise.
pub(in crate::gpu) struct Timing {
    writer: Writer,
    pass: PassId,
    expected: SetupExpected,
    price: C2Price,
    begun: Option<PartPriceStart>,
    epoch: u64,
    /// Ticks of this walk's own bind and close work (what a refused pass reports as its preflight).
    work: u64,
    clock: u64,
}

impl Timing {
    /// None unless the window is a native whole-pass window that accepts this pass.
    fn begin(win: &SealWindow, buffer: u32, submission: u32, occurrence: u32) -> Option<Timing> {
        let (recorder, flip) = report::wholepass_window(flightrec::accepted_sequence())?;
        if recorder.side() != Side::Native { return None; }
        let writer = recorder.writer()?;
        let pass = PassId::new(recorder.view()?, flip, submission, buffer, occurrence)?;
        Some(Timing { writer, pass, expected: SetupExpected { clear: false, close: true }, price: C2Price::new(true), begun: None,
            epoch: win.epoch, work: 0, clock: flightrec::now() })
    }

    /// The setup the checked record needs: a Begin, a fused clear when the seal shows one, a close.
    fn expect(&mut self, clear: bool) {
        self.expected = SetupExpected { clear, close: true };
        self.writer.expect_setup(self.pass, self.expected);
    }

    /// The part's first charged operation (the close), after any rejected attempt.
    fn start(&mut self) { self.begun = self.price.whole_pass_begin(); }

    /// A published pass: the exclusive C2 phases (sync, bindings and state never happen in a whole pass), folded into
    /// the window's totals, then the owned part to the recorder.
    fn owned(mut self, members: u32) {
        let omitted = [C2Phase::Sync, C2Phase::Bindings, C2Phase::State];
        match self.begun.take().and_then(|start| self.price.whole_pass(start, &omitted)) {
            Some(price) if members > 0 => self.writer.owned_part(self.pass, members, self.expected, price),
            _ => self.writer.drop_evidence(),
        }
        super::fold_whole_price(self.epoch, &self.price);
    }

    /// A refused pass: its own bind and close work is the preflight, its capture inapplicable (the seal was made by
    /// the producer, not the CP). Neither is an owned phase.
    fn refused(mut self) {
        self.writer.refused(Some(0), Some(self.work));
    }
}

fn tick(timing: &mut Option<Timing>) -> u64 { if timing.is_some() { flightrec::now() } else { 0 } }

/// Charges `phase` with the time since `from`.
fn note(timing: &mut Option<Timing>, phase: C2Phase, from: u64) { note_less(timing, phase, from, 0) }

/// Charges `phase` with the time since `from`, less `less` ticks timed as setup (setup is never a C2 phase).
fn note_less(timing: &mut Option<Timing>, phase: C2Phase, from: u64, less: u64) {
    let Some(t) = timing else { return };
    let spent = flightrec::now().saturating_sub(from);
    t.work += spent;
    t.price.note(phase, spent.saturating_sub(less));
}

/// Runs `f` as the pass's setup operation `phase`: its interval goes to the writer.
fn bracket<T>(timing: &mut Option<Timing>, phase: SetupPhase, f: impl FnOnce() -> T) -> T { bracket_ticks(timing, phase, f).1 }

/// `bracket`, with the ticks the operation took (0 when not timed).
fn bracket_ticks<T>(timing: &mut Option<Timing>, phase: SetupPhase, f: impl FnOnce() -> T) -> (u64, T) {
    let Some(t) = timing else { return (0, f()) };
    let timer = t.writer.pass_setup_begin(t.pass, Side::Native, phase);
    let from = flightrec::now();
    let out = f();
    let spent = flightrec::now().saturating_sub(from);
    t.work += spent;
    if let Some(timer) = timer { t.writer.pass_setup_end(timer, None); }
    (spent, out)
}

/// The guest submission of a queue: passes open at the DCB's submit are published refused `spot_pass_unclosed`
/// (the 7B feed contract, point 1). Armed only; called from the guest `submit` before 7B's fold.
pub(in crate::gpu) fn submit_cut(queue_id: u32, buffers: &[(u64, u32)]) {
    if queue_id != crate::gpu::GFX || !armed() { return; }
    let epoch = super::super::epoch();
    for key in seal::open_at_submit(epoch, buffers) {
        sw_feed::publish_refused(key, name::UNCLOSED);
        count_refusal(name::UNCLOSED);
        spot_fate(key.epoch, key.producer, key.bind_serial, name::UNCLOSED);
    }
}

// ---------------------------------------------------------------------------------------------
// Tests: the whole flow over fakes (no GPU, no live CP). The mini CP below walks a word stream the way `Cp::run_body`
// does at depth 1: the loop-top step, suppression of draws and dispatches while a pass is open, and a replay from the bind.

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::prepare::spot::tests as fx;
    use super::super::whole_feed::Credit;
    use crate::gpu::exec::open_pass::PassSlot;
    use crate::gpu::native_pass::sw_feed::{self, Call};
    use crate::gpu::native_pass::witness::BatchDisposition;
    use crate::gpu::vk::defer;
    use ash::vk::Handle;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use crate::gpu::native_pass::direct::{
        bindings::{Guest, ReadLog}, depth_slots::LiveStore, store_client::{SettleEpoch, Settled, SpanKind},
    };

    thread_local! { static ORDER: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) }; }

    /// What the close handed the slot walk (`SlotEnd`): the span's packets, the members, the write set, the streamout proof,
    /// the own list and the span's refusal.
    type EndSeen = (Vec<SpanPacket>, Vec<u64>, Result<Vec<(u64, u64)>, &'static str>, Result<(), &'static str>,
        Vec<span_own::OwnPacket>, Result<(), &'static str>);

    thread_local! { static ENDS: RefCell<Vec<EndSeen>> = const { RefCell::new(Vec::new()) }; }
    // What each `Facts::credit` call saw: (the commit_pass answer it was given, whether 7B's commit was already logged).
    thread_local! { static CREDIT_SEEN: RefCell<Vec<(bool, bool)>> = const { RefCell::new(Vec::new()) }; }
    /// The draws the credit's precheck was asked at, in order: (packet, map generation, 7B calls logged so far).
    thread_local! { static PRECHECKED: RefCell<Vec<(u64, u64, usize)>> = const { RefCell::new(Vec::new()) }; }
    /// The reasons the credit was withdrawn with, in order.
    thread_local! { static WITHDRAWN: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) }; }
    /// The settlements the close put on the batch (the batch it was attached for, the settlement), in order.
    thread_local! { static ATTACHED: RefCell<Vec<(u64, Box<dyn Settlement>)>> = const { RefCell::new(Vec::new()) }; }
    /// What the fake credit was asked, in order (`commit`, `at`, `withdraw`), with the 7B calls the test logs between.
    thread_local! { static CREDIT_EVENTS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) }; }

    /// The credit a fake facts gives the pass: `at` answers `answer`.
    struct FakeCredit { answer: Result<(), &'static str> }

    impl Credit for FakeCredit {
        fn at(&self, _: u64, _: u64) -> Result<u8, &'static str> { CREDIT_EVENTS.with_borrow_mut(|e| e.push("at")); self.answer.map(|()| 0) }
        fn precheck(&self, _: u64, _: u64) -> Result<(), &'static str> { CREDIT_EVENTS.with_borrow_mut(|e| e.push("precheck")); self.answer }
        fn commit(&self) -> bool { CREDIT_EVENTS.with_borrow_mut(|e| e.push("commit")); true }
        fn withdraw(&self, why: &'static str) { WITHDRAWN.with_borrow_mut(|w| w.push(why)); CREDIT_EVENTS.with_borrow_mut(|e| e.push("withdraw")); }
    }

    impl Drop for FakeCredit {
        fn drop(&mut self) { CREDIT_EVENTS.with_borrow_mut(|e| e.push("drop")); }
    }
    /// The write set each `resolve_slots` call was handed (`SlotClose::written`).
    thread_local! { static RESOLVE_WRITTEN: RefCell<Vec<Result<Vec<(u64, u64)>, &'static str>>> = const { RefCell::new(Vec::new()) }; }

    /// Notes one step of the close, in the order it ran.
    fn logged(step: &'static str) { ORDER.with_borrow_mut(|order| order.push(step)); }

    /// A settle source that proves everything (the fake close reads nothing).
    struct Quiet;

    impl SettleSource for Quiet {
        fn settle_epoch(&mut self) -> SettleEpoch { SettleEpoch::new(1) }
        fn settled(&mut self, _: &ReadLog, _: SpanKind, _: &SettleEpoch) -> Settled { Settled::Proven }
    }

    const BASE: u64 = 0x1000;
    const REG: u16 = 0x10;
    const CBS: [u64; 2] = [93, 94];

    // -- packets --
    fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
        let mut v = vec![0xC000_0000 | ((payload.len() as u32 - 1) << 16) | (opcode << 8)];
        v.extend_from_slice(payload);
        v
    }
    fn state(reg: u32, value: u32) -> Vec<u32> { pkt(op::SET_CONTEXT_REG, &[reg, value]) }
    fn draw() -> Vec<u32> { pkt(op::DRAW_INDEX_AUTO, &[3, 2]) }
    fn dispatch() -> Vec<u32> { pkt(op::DISPATCH_DIRECT, &[1, 1, 1, 1]) }
    fn nop() -> Vec<u32> { pkt(op::NOP, &[0]) }
    fn release() -> Vec<u32> { pkt(op::RELEASE_MEM, &[0; 6]) }
    fn words(parts: &[Vec<u32>]) -> Vec<u32> { parts.concat() }
    fn window(words: &[u32]) -> SealWindow {
        SealWindow { epoch: 1, producer: 2, bind_serial: 77, cb: BASE, bind: BASE, close: BASE + 4 * words.len() as u64 }
    }
    fn reader(mem: &[u32]) -> impl Fn(u64) -> Option<u32> + '_ {
        move |a| a.checked_sub(BASE).and_then(|off| mem.get((off / 4) as usize).copied())
    }

    /// state, draw, nop: the standard interval.
    fn standard() -> Vec<u32> { words(&[state(u32::from(REG), 5), draw(), nop()]) }

    // -- the fake backend --
    struct FakeBe {
        slot: PassSlot,
        claim_err: Option<&'static str>,
        hazard: bool,
        wgen: Cell<u64>,
        cb: Option<u64>,
        sgpr_short: bool,
        room_calls: u32,
        private: bool,
        publish_err: Option<&'static str>,
        finish_err: Option<&'static str>,
        after: u32,
        leading: u32,
        claims: u32,
        /// The close's resolver is statically unavailable under this name.
        slots_gone: Option<&'static str>,
        /// The one commit of the slot walk refuses with this name.
        commit_err: Option<&'static str>,
        /// A batch ends after the publish (the batch recording is no longer the draws' batch).
        batch_ends: bool,
    }

    impl FakeBe {
        fn new() -> Self {
            Self { slot: PassSlot::default(), claim_err: None, hazard: false, wgen: Cell::new(1), cb: Some(CBS[0]), sgpr_short: false,
                room_calls: 0, private: false, publish_err: None, finish_err: None, after: 0, leading: 0, claims: 0, slots_gone: None,
                commit_err: None, batch_ends: false }
        }
    }

    thread_local! { static CLOSES: RefCell<Vec<CloseFacts>> = const { RefCell::new(Vec::new()) }; }

    impl Backend for FakeBe {
        type Record = ();
        type Done = ();
        fn pass_open(&mut self, id: u64, open: u32, close: u32, regs: Vec<(u32, u32)>) -> Result<(), PassRefusal> {
            self.slot.begin(id, open, close, regs, true)
        }
        fn pass_take(&mut self, id: u64) -> Result<OpenPass, PassRefusal> { self.slot.take(id) }
        fn pass_drop(&mut self, why: PassRefusal) -> Option<u64> { self.slot.drop_with(why) }
        fn pass_veto(&mut self, why: PassRefusal) { if let Some(p) = self.slot.open_mut() { p.veto(why); } }
        fn pass_witness(&mut self, w: DrawWitness) { if let Some(p) = self.slot.open_mut() { p.witness_draw(w); } }
        fn claim(&mut self, _: &dyn Facts) -> Result<Option<BackingHold>, &'static str> {
            self.claims += 1;
            match self.claim_err { Some(why) => Err(why), None => Ok(None) }
        }
        fn hazards(&self, _: &[(Tsharp, u64)], keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal> {
            logged("hazards");
            assert!(!keys.is_empty(), "the target's key seeds the hazard check");
            if self.hazard { Err(PassRefusal::DepthOverwriteOrderUnproved) } else { Ok(()) }
        }
        fn read_gen(&self, _: &ReadKey) -> Option<ReadGen> { Some(ReadGen { lookup_gen: 1, write_gen: self.wgen.get() }) }
        fn cb(&self) -> Option<vk::CommandBuffer> { self.cb.map(vk::CommandBuffer::from_raw) }
        fn sgpr_free(&self) -> usize { if self.sgpr_short && self.room_calls == 0 { 0 } else { 1 << 20 } }
        fn room_batch(&mut self) -> Result<(), PassRefusal> { self.room_calls += 1; Ok(()) }
        fn leading_end(&mut self) { self.leading += 1; }
        fn batch(&self) -> u64 { if self.batch_ends && self.after > 0 { 9 } else { 8 } }
        fn private(&self) -> bool { self.private }
        fn record(&self, _: prep::PassRecord<(), ()>, _: Option<BackingHold>, _: ProvenTarget) -> Result<(), &'static str> { logged("record"); Ok(()) }
        fn slots_available(&self) -> Result<(), &'static str> { self.slots_gone.map_or(Ok(()), Err) }
        fn slot_walk(&mut self, end: &SlotEnd<'_>, _held: Option<HeldEpoch>, resolve: &mut dyn FnMut(SlotClose<'_>) -> Result<(), &'static str>) -> Result<(), &'static str> {
            logged("walk");
            ENDS.with_borrow_mut(|ends| ends.push((end.packets.to_vec(), end.members.to_vec(), end.written.clone(), end.streamout,
                end.own.to_vec(), end.refused)));
            // (As `close_walk` does: no span, no walk.)
            end.refused?;
            resolve(SlotClose {
                resolver: &mut super::super::close_resolver::RefuseAllResolver, settle: &mut Quiet, guest: &mut Guest::new(),
                store: &LiveStore, map_gen: 1, written: end.written.as_deref().map_err(|why| *why),
            })?;
            logged("commit");
            match self.commit_err { Some(why) => Err(why), None => Ok(()) }
        }
        fn stage_sgpr(&mut self, _: &[u32]) -> Result<Uploaded, &'static str> { logged("stage_sgpr"); Ok(Uploaded::default()) }
        fn finish(&self, cb: vk::CommandBuffer, _: &(), close: CloseFacts) -> Result<(), &'static str> {
            let device = defer::test_device();
            let all = vk::PipelineStageFlags::ALL_COMMANDS;
            let memory = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            unsafe {
                device.cmd_end_rendering(cb);
                device.cmd_pipeline_barrier(cb, all, all, vk::DependencyFlags::empty(), &[memory], &[], &[]);
            }
            CLOSES.with_borrow_mut(|c| c.push(close));
            match self.finish_err { Some(why) => Err(why), None => Ok(()) }
        }
        fn publish(&self, _: &(), _: &()) -> Result<(), &'static str> {
            match self.publish_err { Some(why) => Err(why), None => Ok(()) }
        }
        fn after_publish(&mut self) { self.after += 1; }
        fn attach_issue(&mut self, batch: u64, issue: Box<dyn Settlement>) -> Result<(), Box<dyn Settlement>> {
            if batch != self.batch() { return Err(issue); }
            ATTACHED.with_borrow_mut(|attached| attached.push((batch, issue)));
            Ok(())
        }
    }

    // -- the fake CP --
    struct FakePort {
        serial: Result<(), &'static str>,
        regs: Vec<u32>,
        restored: Vec<Vec<u32>>,
        be: FakeBe,
        /// The register file holds no valid word, ever (the CP never held the witness registers).
        invalid: bool,
        /// The register file holds no valid word until the interval's first state packet sets one (the witness registers
        /// are not valid at the bind, valid at the draws).
        unseeded: bool,
    }

    impl FakePort {
        fn new() -> Self {
            let mut regs = vec![0; 0x40];
            regs[usize::from(REG)] = 3;
            Self { serial: Ok(()), regs, restored: Vec::new(), be: FakeBe::new(), invalid: false, unseeded: false }
        }
    }

    impl Port for FakePort {
        type State = Vec<u32>;
        type B = FakeBe;
        fn serial(&self) -> Result<(), &'static str> { self.serial }
        fn place(&self) -> (u32, u32) { (0, 0) }
        fn ctx(&self, index: u32) -> Option<u32> { if self.invalid || self.unseeded { None } else { self.regs.get(index as usize).copied() } }
        fn save(&self) -> Vec<u32> { self.regs.clone() }
        fn restore(&mut self, state: &Vec<u32>) { self.restored.push(state.clone()); self.regs = state.clone(); }
        fn backend(&mut self) -> Option<&mut FakeBe> { Some(&mut self.be) }
    }

    // -- the fake facts --
    struct FakeFacts {
        key: sw_feed::PassKey,
        clear: bool,
        lowered: Option<Vec<(u16, u32)>>,
        reads_err: bool,
        appended: RefCell<Vec<u64>>,
        saw_draws: Rc<Cell<usize>>,
        /// (packet, table, words) of the one pair load the pass copied.
        pairs: Option<(u64, u64, Vec<u32>)>,
        /// The header word of the copied pair packet.
        pair_header: u32,
        /// The close's resolve refuses with this name.
        resolve_err: Option<&'static str>,
        /// The target's proven planes (None: not proven).
        planes: Option<crate::gpu::images::CheckedPlanes>,
        /// The record's veto (`span_gate`), and the own list with the streamout proof the facts give for the span.
        gate: Result<(), &'static str>,
        span: Result<span_own::OwnSpan, &'static str>,
        /// The credit's audit answer (None: these facts hold no credit).
        credit: Option<Result<(), &'static str>>,
        /// What the credit's precheck answers at each draw.
        precheck: Result<(), &'static str>,
        /// The last draw's position the boundary proof names (the append gives `fx::LAST` too).
        last_draw: prep::DrawPos,
        /// What the commit's feed re-check answers.
        feed: Result<(), &'static str>,
        /// What the store's layout says of the pass's resources: binds an image or a sampler, or is unread.
        needs_source: Result<bool, &'static str>,
        /// The code hashes of each draw's proven pair, and how many times they were asked for.
        shader_pairs: Vec<Option<(u64, Option<u64>)>>,
        pair_reads: Rc<Cell<u32>>,
    }

    impl Facts for FakeFacts {
        fn shader_pairs(&self) -> Vec<Option<(u64, Option<u64>)>> {
            self.pair_reads.set(self.pair_reads.get() + 1);
            self.shader_pairs.clone()
        }
        fn needs_native_source(&self) -> Result<bool, &'static str> { self.needs_source }
        fn feed_still_absent(&self) -> Result<(), &'static str> { self.feed }
        fn precheck(&self, at: u64, map_gen: u64) -> Result<(), &'static str> {
            PRECHECKED.with_borrow_mut(|seen| seen.push((at, map_gen, sw_feed::log::peek().len())));
            self.precheck
        }
        fn span_gate(&self) -> Result<(), &'static str> { self.gate }
        fn own_span(&self, _: &[SpanPacket]) -> Result<span_own::OwnSpan, &'static str> { self.span.clone() }
        fn target(&self) -> Result<ProvenTarget, &'static str> {
            let key = ImageKey { base: 0x8000, format: vk::Format::D32_SFLOAT_S8_UINT, width: 96, height: 64, levels: 1, layers: 1,
                ty3d: false, cube: false };
            Ok(ProvenTarget { key, view_key: (key.format, vk::ImageViewType::TYPE_2D, 0, 0, 0, 0, [0; 4], 0), mip: 0, layer: 0, planes: self.planes })
        }
        fn clear_expected(&self) -> bool { self.clear }
        fn draw_reads(&mut self, _: u32, _: u64) -> Result<Vec<ReadKey>, &'static str> {
            if self.reads_err { return Err(name::READS_UNREAD); }
            Ok(vec![ReadKey { base: 0x9000, format: 37, width: 8, height: 8, layers: 1, levels: 1, flags: 0 }])
        }
        fn witness_regs(&self) -> &'static [u16] { &[REG] }
        fn spot_input<'a>(&'a self, draws: &[DrawRegs], admitted: &'a [PacketKind]) -> Result<prep::SpotInput<'a>, &'static str> {
            self.saw_draws.set(draws.len());
            let mut input = fx::input(&[fx::DRAW], 1, 0);
            input.boundary = prep::Proved::Yes(prep::Boundary { bind: 20, close: 30, events: &[fx::DRAW], last_draw: self.last_draw, queue: 0,
                admission: admitted });
            Ok(input)
        }
        fn lowered_witness(&self, _: u32) -> Option<Vec<(u16, u32)>> { self.lowered.clone() }
        fn sgpr_need(&self) -> usize { 64 }
        fn resolve_slots(&self, close: SlotClose<'_>) -> Result<(), &'static str> {
            logged("resolve");
            assert_eq!(close.map_gen, 1);
            RESOLVE_WRITTEN.with_borrow_mut(|seen| seen.push(close.written.map(<[(u64, u64)]>::to_vec)));
            match self.resolve_err { Some(why) => Err(why), None => Ok(()) }
        }
        fn slots_committed(&self) { logged("sampled"); }
        fn start_part(&self, _: Uploaded) -> Result<(), &'static str> { logged("start_part"); Ok(()) }
        fn append(&self, cb: vk::CommandBuffer, ordinal: u64, cold: bool) -> prep::DrawPos {
            assert!(cold);
            let device = defer::test_device();
            unsafe { device.cmd_draw_indexed(cb, 3, 1, 0, 0, ordinal as u32); }
            self.appended.borrow_mut().push(ordinal);
            fx::LAST
        }
        fn pair_copy(&self, at: u64) -> Option<(u64, Vec<u32>, u32)> {
            self.pairs.as_ref().filter(|p| p.0 == at).map(|p| (p.1, p.2.clone(), self.pair_header))
        }
        fn pair_check(&self, at: u64, live: &[u32]) -> Result<(), &'static str> {
            let copy = self.pairs.as_ref().filter(|p| p.0 == at).ok_or("clip_pair_window_unproven")?;
            if copy.2 == live { Ok(()) } else { Err("clip_pair_changed_at_use") }
        }
        fn key(&self) -> sw_feed::PassKey { self.key }
        fn settlement(&self, draws: &[DrawRegs], committed: bool, map_gen: u64) -> Option<Box<dyn Settlement>> {
            let answer = self.credit?;
            let logged = sw_feed::log::peek().contains(&Call::Commit(self.key));
            CREDIT_SEEN.with_borrow_mut(|seen| seen.push((committed, logged)));
            // (The real settlement over a fake credit: 7B committed the pass, as the audit needs.)
            let wanted = draws.iter().map(|d| (d.at, Ok(0u8))).collect();
            super::super::issues::PassIssues::boxed(self.key, Vec::new(), Some(Box::new(FakeCredit { answer })), true, map_gen, wanted)
        }
        fn withdraw(&self, why: &'static str) { if self.credit.is_some() { WITHDRAWN.with_borrow_mut(|w| w.push(why)); } }
    }

    struct FakeSource {
        refuse: Option<&'static str>,
        clear: bool,
        lowered: Option<Vec<(u16, u32)>>,
        reads_err: bool,
        saw_draws: Rc<Cell<usize>>,
        pairs: Option<(u64, u64, Vec<u32>)>,
        pair_header: u32,
        resolve_err: Option<&'static str>,
        planes: Option<crate::gpu::images::CheckedPlanes>,
        gate: Result<(), &'static str>,
        span: Result<span_own::OwnSpan, &'static str>,
        credit: Option<Result<(), &'static str>>,
        /// What the credit's precheck answers at each draw.
        precheck: Result<(), &'static str>,
        /// The last draw's position the boundary proof names, and what the commit's feed re-check answers.
        last_draw: prep::DrawPos,
        feed: Result<(), &'static str>,
        needs_source: Result<bool, &'static str>,
        /// How many times the source was asked for facts.
        asked: Rc<Cell<u32>>,
        /// The facts' proven pair hashes, and how many times the facts were asked for them.
        shader_pairs: Vec<Option<(u64, Option<u64>)>>,
        pair_reads: Rc<Cell<u32>>,
    }

    impl FakeSource {
        fn new() -> Self {
            Self { refuse: None, clear: true, lowered: Some(vec![(REG, 5)]), reads_err: false, saw_draws: Rc::default(), pairs: None,
                pair_header: pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), resolve_err: None, planes: None, gate: Ok(()), span: Ok(span_own::OwnSpan::unproven()), credit: None, precheck: Ok(()),
                last_draw: fx::LAST, feed: Ok(()), needs_source: Ok(true), asked: Rc::default(),
                shader_pairs: Vec::new(), pair_reads: Rc::default() }
        }
    }

    impl FactsSource for FakeSource {
        fn facts(&self, win: &SealWindow, _: &mut dyn FnMut(Arc<seal::SpotPassCapture>) -> Result<BindInputs, &'static str>)
            -> Result<Box<dyn Facts>, &'static str>
        {
            self.asked.set(self.asked.get() + 1);
            if let Some(why) = self.refuse { return Err(why); }
            Ok(Box::new(FakeFacts { key: sw_feed::PassKey { epoch: win.epoch, producer: win.producer, bind_serial: win.bind_serial },
                clear: self.clear, lowered: self.lowered.clone(), reads_err: self.reads_err, appended: RefCell::default(),
                saw_draws: self.saw_draws.clone(), pairs: self.pairs.clone(), pair_header: self.pair_header, resolve_err: self.resolve_err, planes: self.planes,
                gate: self.gate, span: self.span.clone(), credit: self.credit, precheck: self.precheck,
                last_draw: self.last_draw, feed: self.feed, needs_source: self.needs_source,
                shader_pairs: self.shader_pairs.clone(), pair_reads: self.pair_reads.clone() }))
        }
    }

    // -- the mini CP --
    #[derive(Debug, Default, PartialEq)]
    struct Trace {
        /// The packets the old core executed (address, opcode), in order.
        executed: Vec<(u64, u32)>,
        steps: Vec<Step>,
    }

    /// Walks `mem` (at `BASE`) as `run_body` does at depth 1, with `wcp` (whole off: an idle `WholeCp`).
    fn walk(wcp: &mut WholeCp<Vec<u32>>, port: &mut FakePort, source: &FakeSource, mem: &[u32]) -> Trace {
        let end = BASE + 4 * mem.len() as u64;
        let read = reader(mem);
        let mut trace = Trace::default();
        let mut cur = BASE;
        let mut guard = 0;
        loop {
            guard += 1;
            assert!(guard < 200, "the walk does not end");
            if !wcp.idle() {
                match wcp.step(port, source, cur, end, &read) {
                    Step::Replay { at } => { trace.steps.push(Step::Replay { at }); cur = at; continue; }
                    Step::Published => trace.steps.push(Step::Published),
                    Step::Go => {}
                }
            }
            if cur >= end { break; }
            let at = ((cur - BASE) / 4) as usize;
            let h = mem[at];
            let (opcode, n) = ((h >> 8) & 0xFF, u64::from((h >> 16) & 0x3FFF) + 1);
            let suppressed = wcp.open() && match opcode {
                op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => wcp.suppress_dispatch(),
                op::DRAW_INDEX_AUTO | op::DRAW_INDEX_2 => wcp.suppress_draw(port, cur),
                _ => false,
            };
            if !suppressed {
                trace.executed.push((cur, opcode));
                if opcode == op::SET_CONTEXT_REG { port.regs[mem[at + 1] as usize] = mem[at + 2]; port.unseeded = false; }
            }
            cur += 4 * (n + 1);
        }
        trace
    }

    fn gate() -> Vec<crate::mem::test_state::GroupGuard> {
        let guard = crate::mem::test_state::whole();
        reset_counts();
        let _ = sw_feed::log::take();
        CLOSES.with_borrow_mut(Vec::clear);
        ORDER.with_borrow_mut(Vec::clear);
        ENDS.with_borrow_mut(Vec::clear);
        RESOLVE_WRITTEN.with_borrow_mut(Vec::clear);
        CREDIT_SEEN.with_borrow_mut(Vec::clear);
        WITHDRAWN.with_borrow_mut(Vec::clear);
        ATTACHED.with_borrow_mut(Vec::clear);
        CREDIT_EVENTS.with_borrow_mut(Vec::clear);
        PRECHECKED.with_borrow_mut(Vec::clear);
        guard
    }

    fn pending(words: &[u32]) -> WholeCp<Vec<u32>> {
        let mut wcp = WholeCp::default();
        wcp.pending.push(window(words));
        wcp
    }

    /// What a truncated suffix must leave alone: the list's contents and lengths (not its spare capacity).
    fn list_origin() -> (Option<(u64, u64, usize, usize)>, Option<defer::ListImage>) {
        (defer::native_snapshot().map(|s| (s.generation, s.cb, s.ops_len, s.words_len)), defer::native_image())
    }

    fn claimed() {
        defer::claim([vk::CommandBuffer::from_raw(CBS[0]), vk::CommandBuffer::from_raw(CBS[1])]);
    }

    // ----- scan and admission -----

    fn scanned(parts: &[Vec<u32>]) -> Scan {
        let mem = words(parts);
        scan_interval(&reader(&mem), BASE, BASE + 4 * mem.len() as u64)
    }

    #[test]
    fn the_scan_classifies_the_interval_and_admits_the_whitelist_only() {
        let ok = scanned(&[state(1, 2), draw(), dispatch(), nop()]);
        assert_eq!((ok.draws, ok.dispatches, ok.wait_signal, ok.broken), (1, 1, false, false));
        assert_eq!(ok.kinds, [PacketKind::State, PacketKind::Draw, PacketKind::ClearFill, PacketKind::Nop]);
        assert_eq!(admit(&ok), Ok(()));
        // A wait, signal or end of pipe inside.
        assert_eq!(admit(&scanned(&[state(1, 2), release()])), Err(name::WAIT_SIGNAL));
        // A private NOP (the game's own operation), a predicated packet and an unknown opcode are not admitted.
        assert!(admit(&scanned(&[pkt(op::NOP, &[DS_MAGIC, 1])])).is_err());
        let mut predicated = draw();
        predicated[0] |= 1;
        assert!(admit(&scanned(&[predicated])).is_err());
        assert!(admit(&scanned(&[pkt(0x7f, &[0])])).is_err());
        // A write and a query event: named by `admit_bind`, not on the list.
        assert!(admit(&scanned(&[pkt(op::WRITE_DATA, &[0, 0, 0])])).is_err());
        assert!(admit(&scanned(&[pkt(op::EVENT_WRITE, &[0x15])])).is_err());
        // A chain packet, a word that does not parse, a window that ends inside a packet: not contiguous.
        assert_eq!(admit(&scanned(&[pkt(op::INDIRECT_BUFFER, &[0x2000, 0, (1 << 20) | 4])])), Err(name::NOT_CONTIGUOUS));
        assert_eq!(admit(&scanned(&[vec![0x4000_0000]])), Err(name::NOT_CONTIGUOUS));
        let mut cut = draw();
        cut.pop();
        assert_eq!(admit(&scanned(&[cut])), Err(name::NOT_CONTIGUOUS));
        // A call is followed into its child: the child's draw counts.
        let call = pkt(op::INDIRECT_BUFFER, &[(BASE + 16) as u32, 0, 6]);
        let mem = words(&[call, state(1, 2), draw()]);
        let scan = scan_interval(&reader(&mem), BASE, BASE + 16);
        assert_eq!((scan.draws, scan.broken), (1, false));
        assert_eq!(scan.kinds[0], PacketKind::IbChain);
    }

    // ----- the armed fixture, end to end -----

    #[test]
    fn an_armed_pass_binds_walks_suppressed_closes_natively_and_hands_the_image_back() {
        let _g = gate();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        let source = FakeSource::new();
        let before = list_origin();
        let trace = walk(&mut wcp, &mut port, &source, &mem);
        // The old core ran the state and the nop; the draw was suppressed; the pass published at the close.
        assert_eq!(trace.executed, [(BASE, op::SET_CONTEXT_REG), (BASE + 24, op::NOP)]);
        assert_eq!(trace.steps, [Step::Published]);
        assert_eq!(port.regs[usize::from(REG)], 5, "the state packet ran once");
        assert!(port.restored.is_empty());
        assert_eq!((port.be.claims, port.be.leading, port.be.after), (1, 1, 1));
        assert!(port.be.slot.open().is_none(), "the executor's pass ended at the close");
        assert_eq!(source.saw_draws.get(), 1, "the spot input saw the one draw the CP walked");
        // The suffix is in the batch list now.
        assert_ne!(list_origin(), before);
        // The window facts the close handed R-RES: nothing happened inside, proved.
        let closes = CLOSES.take();
        assert_eq!(closes.len(), 1);
        let close = closes[0];
        assert_eq!(close.window, WindowFacts { batch_end_unproved: Fact::Absent, closing_private: Fact::Absent,
            seal_wait_signal_or_submit: Fact::Absent, flush_serves_wait: Fact::Absent });
        assert_eq!(close.room_batch_ends, 0);
        assert!(close.view.is_some());
        assert_eq!(close.last_draw, (8, 35));
        // 7B: commit only after the publish, nothing retired.
        let key = sw_feed::PassKey { epoch: 1, producer: 2, bind_serial: 77 };
        assert_eq!(sw_feed::log::take(), [Call::Commit(key)]);
        let (opened, published, replayed, refused) = totals();
        assert_eq!((opened, published, replayed, refused.len()), (1, 1, 0, 0));
        let mut rows = String::new();
        render_rows(&mut rows, "N", Some(1));
        assert!(rows.starts_with("NPASS WHOLE_SPOT label=N view=1 opened=1 published=1 replayed=0 refused=0"), "{rows}");
        assert!(rows.contains("NPASS SPOT_DEPTH label=N view=1 pass_id=unknown"), "{rows}");
        assert!(rows.contains("draws=1 published=1 saved=0 pixels=unavailable"), "{rows}");
        let _ = defer::release();
    }

    #[test]
    fn a_whole_pass_of_proven_22d_draws_reports_pair_22d_and_unarmed_nothing_is_read() {
        let _g = gate();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let pair_rows = |armed: bool| {
            let mut rows = String::new();
            render_rows(&mut rows, "N", Some(1));
            assert_eq!(rows.contains("NPASS SPOT_FATE_PAIR"), armed, "{rows}");
            rows.lines().filter(|l| l.starts_with("NPASS SPOT_FATE_PAIR ")).map(str::to_owned).collect::<Vec<_>>()
        };
        // Unarmed (no Spot accounting for the window): the facts are never asked for their pairs, nothing is kept.
        let mut source = FakeSource::new();
        source.shader_pairs = vec![Some((PAIR_22D.0, Some(PAIR_22D.1)))];
        let trace = walk(&mut pending(&mem), &mut FakePort::new(), &source, &mem);
        assert_eq!(trace.steps, [Step::Published]);
        assert_eq!(source.pair_reads.get(), 0);
        assert_eq!(LEDGER.lock().pairs.len(), 0);
        pair_rows(false);
        let _ = defer::release();
        // Armed, every draw's pair proven and 22d: the published pass is a 22d pass.
        reset_counts();
        spot_arm_for_test(1);
        claimed();
        let trace = walk(&mut pending(&mem), &mut FakePort::new(), &source, &mem);
        assert_eq!(trace.steps, [Step::Published]);
        assert_eq!(source.pair_reads.get(), 1);
        assert_eq!(pair_rows(true), [
            "NPASS SPOT_FATE_PAIR label=N view=1 pair=0x22d250101b38605c:0x45295a6ac80f2c33 passes=1 published=1",
            "NPASS SPOT_FATE_PAIR label=N view=1 pair=other passes=0",
            "NPASS SPOT_FATE_PAIR label=N view=1 pair=unresolved passes=0"]);
        let _ = defer::release();
        // A draw whose hash could not be read, and facts that give none: unresolved, never 22d.
        for pairs in [vec![None], Vec::new()] {
            reset_counts();
            spot_arm_for_test(1);
            claimed();
            let mut source = FakeSource::new();
            source.shader_pairs = pairs;
            walk(&mut pending(&mem), &mut FakePort::new(), &source, &mem);
            let rows = pair_rows(true);
            assert!(rows[0].ends_with("passes=0") && rows[2].contains("pair=unresolved passes=1 published=1"), "{rows:?}");
            let _ = defer::release();
        }
    }

    #[test]
    fn a_pass_the_executor_refuses_at_publish_replays_once_and_leaves_the_list_as_it_was() {
        let _g = gate();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let source = FakeSource::new();
        // The same interval, whole off: the reference run.
        let mut off_port = FakePort::new();
        let off = walk(&mut WholeCp::default(), &mut off_port, &source, &mem);
        assert_eq!(off.executed.len(), 3);
        let before = list_origin();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        port.be.publish_err = Some("handback_commit_unproved");
        let trace = walk(&mut wcp, &mut port, &source, &mem);
        // The walk executed the state and the nop, was refused, then the replay ran every packet once.
        assert_eq!(trace.steps, [Step::Replay { at: BASE }]);
        assert_eq!(trace.executed.len(), 2 + off.executed.len());
        assert_eq!(trace.executed[2..], off.executed[..], "the replay is the old core's own run");
        assert_eq!(port.regs, off_port.regs);
        assert_eq!(port.restored.len(), 1);
        assert_eq!(port.restored[0][usize::from(REG)], 3, "the registers went back to the bind");
        // The batch list is byte-equal to where it started (the suffix was truncated, never published).
        assert_eq!(list_origin(), before);
        assert!(port.be.slot.open().is_none());
        let key = sw_feed::PassKey { epoch: 1, producer: 2, bind_serial: 77 };
        assert_eq!(sw_feed::log::take(), [Call::Retire(key, Some("handback_commit_unproved"))]);
        let (opened, published, replayed, refused) = totals();
        assert_eq!((opened, published, replayed), (1, 0, 1));
        assert_eq!(refused, [("handback_commit_unproved", 1)]);
        let _ = defer::release();
    }

    /// One armed walk of the standard interval over `source` that the close refuses under `why`: the pass replays once, the
    /// batch list is as it was, and 7B hears one retire under that name.
    fn refused_at_the_close(source: &FakeSource, why: &'static str) {
        let _g = gate();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let before = list_origin();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        let trace = walk(&mut wcp, &mut port, source, &mem);
        assert_eq!(trace.steps, [Step::Replay { at: BASE }], "{why}");
        assert_eq!(list_origin(), before, "the suffix was truncated, never published");
        assert!(port.be.slot.open().is_none());
        assert_eq!(port.be.after, 0);
        let key = sw_feed::PassKey { epoch: 1, producer: 2, bind_serial: 77 };
        assert_eq!(sw_feed::log::take(), [Call::Retire(key, Some(why))]);
        assert_eq!(totals().3, [(why, 1)]);
        let _ = defer::release();
    }

    #[test]
    fn a_last_draw_that_moved_between_the_spot_input_and_the_append_refuses_boundary_unproved() {
        // The spot input runs before the append: its last draw is a prediction, the append gave (8, 35).
        let moved = FakeSource { last_draw: prep::DrawPos { batch: 8, uses: 34 }, ..FakeSource::new() };
        refused_at_the_close(&moved, name::BOUNDARY_UNPROVED);
        assert_eq!(name::BOUNDARY_UNPROVED, "boundary_unproved");
        // Another batch is another position too.
        let other = FakeSource { last_draw: prep::DrawPos { batch: 7, uses: 35 }, ..FakeSource::new() };
        refused_at_the_close(&other, name::BOUNDARY_UNPROVED);
    }

    #[test]
    fn a_depth_feed_that_appeared_after_the_spot_input_refuses_depth_feed_order_unproved_at_the_commit() {
        let feed = FakeSource { feed: Err("depth_feed_order_unproved"), ..FakeSource::new() };
        refused_at_the_close(&feed, "depth_feed_order_unproved");
    }

    #[test]
    fn a_witness_refusal_replays_to_exactly_what_off_runs() {
        let _g = gate();
        let mem = words(&[state(u32::from(REG), 5), draw(), dispatch(), nop()]);
        let source = FakeSource { lowered: Some(vec![(REG, 99)]), ..FakeSource::new() };
        let mut off = FakePort::new();
        let reference = walk(&mut WholeCp::default(), &mut off, &source, &mem);
        claimed();
        let _device = defer::test_device();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        let trace = walk(&mut wcp, &mut port, &source, &mem);
        // Refused by the witness compare; the interval then ran once, old, from the bind.
        assert_eq!(trace.steps, [Step::Replay { at: BASE }]);
        let replayed: Vec<_> = trace.executed.iter().rev().take(reference.executed.len()).rev().copied().collect();
        assert_eq!(replayed, reference.executed);
        assert_eq!(port.regs, off.regs);
        assert_eq!(totals().3, [("pass_witness_mismatch", 1)]);
        let _ = defer::release();
    }

    #[test]
    fn off_changes_nothing() {
        let _g = gate();
        // Not armed (the test process never arms): `enter` leaves the CP idle, `step` is never reached.
        assert!(!armed());
        let mut wcp: WholeCp<Vec<u32>> = WholeCp::default();
        wcp.enter(BASE, 16);
        assert!(wcp.idle() && !wcp.open());
        assert!(!wcp.suppress_dispatch());
        let mut port = FakePort::new();
        assert!(!wcp.suppress_draw(&mut port, BASE));
        assert!(port.restored.is_empty());
        // With nothing counted, no row is printed and 7B hears nothing.
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert_eq!(rows, "");
        submit_cut(0, &[(BASE, 4)]);
        submit_cut(crate::gpu::GFX, &[(BASE, 4)]);
        assert_eq!(sw_feed::log::take(), []);
        // A whole walk with the whole pass idle executes every packet, in order.
        let mem = standard();
        let trace = walk(&mut wcp, &mut port, &FakeSource::new(), &mem);
        assert_eq!(trace.executed.len(), 3);
        assert_eq!(totals(), (0, 0, 0, Vec::new()));
    }

    #[test]
    fn off_adds_no_work_no_reads_no_facts_and_the_rows_stay_byte_equal() {
        let _g = gate();
        assert!(!armed());
        // Off, the loop-top check never scans (the span's packet list is made by the scan, which only a bind runs), never
        // reads a guest word and never asks for facts or a resolver.
        let reads = Cell::new(0u32);
        let counting = |_: u64| { reads.set(reads.get() + 1); Some(0u32) };
        let mem = standard();
        let source = FakeSource::new();
        let mut wcp: WholeCp<Vec<u32>> = WholeCp::default();
        let mut port = FakePort::new();
        wcp.enter(BASE, mem.len() as u32);
        for cur in (0..mem.len() as u64).map(|i| BASE + 4 * i) {
            assert_eq!(wcp.step(&mut port, &source, cur, BASE + 4 * mem.len() as u64, &counting), Step::Go);
        }
        assert_eq!((reads.get(), source.asked.get()), (0, 0));
        assert!(wcp.idle() && ENDS.with_borrow(Vec::is_empty) && ORDER.with_borrow(Vec::is_empty));
        // The whole walk executes every packet as before and no row is made: the output is the same empty bytes it was, and
        // a refusal name the close added never reaches a counter.
        let trace = walk(&mut wcp, &mut port, &source, &mem);
        assert_eq!(trace.executed.len(), 3);
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert_eq!(rows.as_bytes(), b"");
        assert_eq!(totals(), (0, 0, 0, Vec::new()));
        // (Off, no bind runs: the span-writer count is zero and prints no row.)
        assert_eq!(span_writer_totals(), (0, 0, 0, 0));
        assert!(port.restored.is_empty());
    }

    // ----- every Spot pass the capture opened ends in one named bucket (round 12) -----

    /// One pass through the mini CP as the accounting sees it: the capture opened it (`spot_opened`), the window is
    /// `(producer 2, serial)`, `setup` shapes the port and the facts.
    fn accounted_pass(serial: u64, setup: impl FnOnce(&mut FakePort, &mut FakeSource)) -> Trace {
        spot_opened(1);
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let mut wcp = pending(&mem);
        wcp.pending[0].bind_serial = serial;
        let mut port = FakePort::new();
        let mut source = FakeSource::new();
        setup(&mut port, &mut source);
        let trace = walk(&mut wcp, &mut port, &source, &mem);
        let _ = defer::release();
        trace
    }

    #[test]
    fn a_walk_that_starts_past_a_pending_bind_counts_pass_bind_passed() {
        let _g = gate();
        spot_arm_for_test(1);
        let mem = standard();
        let end = BASE + 4 * mem.len() as u64;
        let read = reader(&mem);
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        spot_opened(1);
        // The cursor is already past the window's bind (it was not at the bind when the check ran).
        assert_eq!(wcp.step(&mut port, &FakeSource::new(), BASE + 8, end, &read), Step::Go);
        assert!(wcp.idle());
        assert_eq!(totals().3, [(name::BIND_PASSED, 1)]);
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert!(rows.contains(" pass_bind_passed=1"), "{rows}");
        assert!(rows.contains("opened_by_capture=1 accounted=1 refated=0 pass_bind_passed=1"), "{rows}");
    }

    #[test]
    fn every_pass_the_capture_opened_ends_in_one_named_bucket_and_a_leak_prints_unaccounted() {
        let _g = gate();
        spot_arm_for_test(1);
        // Published, replayed after the open (the executor refused at the publish), refused at the bind, passed by the
        // cursor, lost at the open, evicted before any lookup found it.
        let published = accounted_pass(1, |_, _| {});
        assert_eq!(published.steps, [Step::Published]);
        let replayed = accounted_pass(2, |port, _| port.be.publish_err = Some("handback_commit_unproved"));
        assert_eq!(replayed.steps, [Step::Replay { at: BASE }]);
        let refused = accounted_pass(3, |_, source| source.refuse = Some("depth_target_unproved"));
        assert_eq!(refused.steps, []);
        spot_opened(1);
        let mem = standard();
        let mut wcp = pending(&mem);
        wcp.pending[0].bind_serial = 4;
        let _ = wcp.step(&mut FakePort::new(), &FakeSource::new(), BASE + 8, BASE + 4 * mem.len() as u64, &reader(&mem));
        spot_opened(1);
        spot_drop(1, 2, 5, name::OPEN_BUSY);
        spot_opened(1);
        spot_evicted(1, &SealWindow { bind_serial: 6, ..window(&mem) });
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        let line = rows.lines().find(|l| l.starts_with("NPASS SPOT_ACCOUNT ")).unwrap_or_default();
        assert!(line.contains(" opened_by_capture=6 accounted=6 refated=0 "), "{rows}");
        assert!(!rows.contains("unaccounted="), "{rows}");
        for bucket in ["published=1", "replayed=1", "depth_target_unproved=1", "pass_bind_passed=1", "spot_open_busy=1", "spot_window_evicted=1"] {
            assert!(line.contains(&format!(" {bucket}")), "{bucket}: {rows}");
        }
        // The counters row prints every field, zero or not, beside the whole-pass row.
        assert!(rows.contains("NPASS SPOT_CAPTURE label=M view=1 opens_seen=0 closes=0 skipped_in_flight=0 orphan_closes=0 passes_reopened=0 passes_lost=0 open_at_disarm=0"), "{rows}");
        // The new tokens end the row (the refusals scorer reads the older fields by name).
        let capture = rows.lines().find(|l| l.starts_with("NPASS SPOT_CAPTURE label=M")).unwrap();
        assert!(capture.ends_with(" max_draws=0 capacity_refused=0"), "{rows}");
        // A pass the capture opened that no bucket names is never hidden.
        spot_opened(1);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert!(rows.contains(" opened_by_capture=7 accounted=6 unaccounted=1 "), "{rows}");
        // A pass named twice keeps its first name and shows as `refated`.
        spot_drop(1, 2, 5, name::OPEN_CAP);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert!(rows.contains(" refated=1 "), "{rows}");
    }

    #[test]
    fn unarmed_the_accounting_counts_nothing_and_prints_nothing_new() {
        let _g = gate();
        assert!(!spot_counting(1));
        spot_opened(1);
        spot_drop(1, 2, 3, name::OPEN_BUSY);
        spot_fate(1, 2, 4, name::PUBLISHED);
        spot_event(1, name::SHARD_BUSY);
        spot_evicted(1, &window(&[0]));
        spot_found(&[window(&[0])]);
        spot_pair(1, 2, 3, &[Some((PAIR_22D.0, Some(PAIR_22D.1)))]);
        // The CP's own paths: a bind passed, a window met no bind.
        let mem = standard();
        let mut wcp = pending(&mem);
        let _ = wcp.step(&mut FakePort::new(), &FakeSource::new(), BASE + 8, BASE + 4 * mem.len() as u64, &reader(&mem));
        assert_eq!(totals(), (0, 0, 0, Vec::new()));
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert_eq!(rows, "");
        let ledger = LEDGER.lock();
        assert_eq!((ledger.opened, ledger.fates.len(), ledger.found.len(), ledger.refated, ledger.pairs.len()), (0, 0, 0, 0, 0));
    }

    /// A pass of `serial` (producer 2): the capture opened it and `fate` ended it.
    fn fated(serial: u64, fate: &'static str) {
        spot_opened(1);
        spot_fate(1, 2, serial, fate);
    }

    fn pair_rows(rows: &str) -> Vec<&str> { rows.lines().filter(|l| l.starts_with("NPASS SPOT_FATE_PAIR ")).collect() }

    #[test]
    fn fates_by_shader_pair_bucket_a_proven_22d_pass_an_other_pass_and_every_unproven_or_mixed_pass() {
        let _g = gate();
        spot_arm_for_test(1);
        let ps = Some(PAIR_22D.1);
        fated(1, name::PUBLISHED);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        // No draw's pair was read: every pass is unresolved, and the row says why.
        assert_eq!(pair_rows(&rows), [
            "NPASS SPOT_FATE_PAIR label=M view=1 pair=0x22d250101b38605c:0x45295a6ac80f2c33 passes=0",
            "NPASS SPOT_FATE_PAIR label=M view=1 pair=other passes=0",
            "NPASS SPOT_FATE_PAIR label=M view=1 pair=unresolved passes=1 published=1 why=no_proven_pair_read"], "{rows}");
        spot_pair(1, 2, 1, &[Some((PAIR_22D.0, ps)), Some((PAIR_22D.0, ps))]);
        fated(2, "depth_target_unproved");
        spot_pair(1, 2, 2, &[Some((1, Some(2))), Some((3, None))]);
        // An unproven draw, a mixed pass, a pass with no draw, and a pass whose pairs were never read.
        fated(3, name::PUBLISHED);
        spot_pair(1, 2, 3, &[Some((PAIR_22D.0, ps)), None]);
        fated(4, "depth_target_unproved");
        spot_pair(1, 2, 4, &[Some((PAIR_22D.0, ps)), Some((1, Some(2)))]);
        fated(5, name::OPEN_BUSY);
        spot_pair(1, 2, 5, &[]);
        fated(6, name::PUBLISHED);
        // The first read of a pass stays.
        spot_pair(1, 2, 6, &[Some((9, ps))]);
        spot_pair(1, 2, 6, &[Some((PAIR_22D.0, ps))]);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert_eq!(pair_rows(&rows), [
            "NPASS SPOT_FATE_PAIR label=M view=1 pair=0x22d250101b38605c:0x45295a6ac80f2c33 passes=1 published=1",
            "NPASS SPOT_FATE_PAIR label=M view=1 pair=other passes=2 depth_target_unproved=1 published=1",
            "NPASS SPOT_FATE_PAIR label=M view=1 pair=unresolved passes=3 depth_target_unproved=1 published=1 spot_open_busy=1"], "{rows}");
        // The pair rows split the SPOT_ACCOUNT buckets: nothing counted twice or dropped.
        assert!(rows.contains("opened_by_capture=6 accounted=6 refated=0 depth_target_unproved=2 published=3 spot_open_busy=1"), "{rows}");
    }

    #[test]
    fn a_window_a_lookup_returned_is_not_found_again_and_its_pass_is_named_once() {
        let _g = gate();
        spot_arm_for_test(1);
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let end = BASE + 4 * mem.len() as u64;
        let store = seal::TestWindows::new(1);
        let mut wcp: WholeCp<Vec<u32>> = WholeCp::default();
        // Frame one: window 10 closes at the bind, the buffer is entered, the CP walks it and it publishes.
        spot_opened(1);
        store.close(SealWindow { bind_serial: 10, ..window(&mem) });
        wcp.take_windows(|| store.find(1, BASE, end));
        assert_eq!(wcp.pending.len(), 1);
        assert_eq!(walk(&mut wcp, &mut FakePort::new(), &FakeSource::new(), &mem).steps, [Step::Published]);
        // Frame two reuses the ring: window 11 closes at the same bind. Only 11 is found, tried, and published.
        spot_opened(1);
        store.close(SealWindow { bind_serial: 11, ..window(&mem) });
        wcp.take_windows(|| store.find(1, BASE, end));
        assert_eq!(wcp.pending.iter().map(|w| w.bind_serial).collect::<Vec<_>>(), [11]);
        assert_eq!(walk(&mut wcp, &mut FakePort::new(), &FakeSource::new(), &mem).steps, [Step::Published]);
        assert_eq!(store.queued(), 0);
        let _ = defer::release();
        assert_eq!(totals().3, []);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert!(rows.contains("opened_by_capture=2 accounted=2 refated=0 published=2"), "{rows}");
        assert!(!rows.contains("pass_bind_passed") && !rows.contains("unaccounted="), "{rows}");
    }

    #[test]
    fn a_window_removed_by_its_lookup_and_never_consumed_stays_accounted_exactly_once() {
        let _g = gate();
        spot_arm_for_test(1);
        let mem = standard();
        let end = BASE + 4 * mem.len() as u64;
        let store = seal::TestWindows::new(1);
        let mut wcp: WholeCp<Vec<u32>> = WholeCp::default();
        spot_opened(1);
        store.close(SealWindow { bind_serial: 20, ..window(&mem) });
        wcp.take_windows(|| store.find(1, BASE, end));
        assert_eq!(store.queued(), 0);
        // The CP stopped before its walk (`clear`): the window left the shard's list, and the report still names it.
        wcp.clear();
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert!(rows.contains("opened_by_capture=1 accounted=1 refated=0 spot_window_unresolved=1"), "{rows}");
        assert!(!rows.contains("unaccounted="), "{rows}");
        // Held by the CP and not reached by the walk of the next buffer: the pass is named by its own fate, once, and the
        // unresolved count gives it up.
        wcp.take_windows(|| store.find(1, BASE, end));
        wcp.pending.push(SealWindow { bind_serial: 21, ..window(&mem) });
        spot_opened(1);
        spot_found(&wcp.pending);
        wcp.take_windows(Vec::new);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert!(rows.contains("opened_by_capture=2 accounted=2 refated=0 pass_bind_unreached=1 spot_window_unresolved=1"), "{rows}");
        assert!(!rows.contains("unaccounted="), "{rows}");
    }

    // ----- the CP's stop at a pending bind (round 15) -----

    fn bind_window(serial: u64, bind: u64) -> SealWindow {
        SealWindow { epoch: 1, producer: 2, bind_serial: serial, cb: BASE, bind, close: bind + 0x20 }
    }

    #[test]
    fn next_bind_never_returns_a_window_the_walk_already_met_or_a_lookup_already_returned() {
        let _g = gate();
        spot_arm_for_test(1);
        let store = seal::TestWindows::new(1);
        let end = BASE + 0x100;
        let mut wcp: WholeCp<Vec<u32>> = WholeCp::default();
        let source = FakeSource::new();
        let mem = standard();
        let read = reader(&mem);
        let mut port = FakePort::new();
        // The port refuses at once: the windows are met and consumed, not opened.
        port.serial = Err(name::NOT_SERIAL);
        spot_opened(1);
        spot_opened(1);
        store.close(bind_window(10, BASE));
        store.close(bind_window(11, BASE + 0x40));
        wcp.take_windows(|| store.find(1, BASE, end));
        assert_eq!(wcp.next_bind(), Some(BASE));
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        // The first window is gone from the next bind the moment it is met.
        assert_eq!(wcp.next_bind(), Some(BASE + 0x40));
        assert_eq!(wcp.step(&mut port, &source, BASE + 0x40, end, &read), Step::Go);
        assert_eq!(wcp.next_bind(), None);
        // The same root buffer is entered again (the next frame's ring): the lookup returned each window once and removed
        // it, so no walked window comes back as a bind to clip at.
        assert_eq!(store.queued(), 0);
        wcp.take_windows(|| store.find(1, BASE, end));
        assert_eq!(wcp.next_bind(), None);
        assert!(wcp.idle());
        // A window the cursor passed is dropped by the step before it can be the next bind.
        store.close(bind_window(12, BASE + 0x10));
        spot_opened(1);
        wcp.take_windows(|| store.find(1, BASE, end));
        assert_eq!(wcp.next_bind(), Some(BASE + 0x10));
        assert_eq!(wcp.step(&mut port, &source, BASE + 0x20, end, &read), Step::Go);
        assert_eq!(wcp.next_bind(), None);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert!(rows.contains(" pass_bind_passed=1") && rows.contains("pass_cp_not_serial=2"), "{rows}");
        assert!(rows.contains("opened_by_capture=3 accounted=3 refated=0"), "{rows}");
    }

    #[test]
    fn a_label_wait_stretch_at_the_bind_refuses_pass_cp_not_serial_and_consumes_the_window() {
        let _g = gate();
        spot_arm_for_test(1);
        let mem = standard();
        let end = BASE + 4 * mem.len() as u64;
        let read = reader(&mem);
        let mut wcp = pending(&mem);
        // The CP is not plain serial (a label-wait stretch is open, which the bind does not settle).
        let mut port = FakePort::new();
        port.serial = Err(name::NOT_SERIAL);
        spot_opened(1);
        assert_eq!(wcp.next_bind(), Some(BASE));
        assert_eq!(wcp.step(&mut port, &FakeSource::new(), BASE, end, &read), Step::Go);
        assert_eq!(totals().3, [(name::NOT_SERIAL, 1)]);
        assert_eq!(wcp.next_bind(), None);
    }

    #[test]
    fn a_bind_the_cp_could_not_stop_at_is_named_by_its_own_refusal_and_dropped() {
        let _g = gate();
        spot_arm_for_test(1);
        let mut wcp: WholeCp<Vec<u32>> = WholeCp::default();
        wcp.pending.push(bind_window(21, BASE + 0x40));
        wcp.pending.push(bind_window(20, BASE));
        spot_opened(1);
        spot_opened(1);
        wcp.refuse_next(name::BIND_INSIDE_RUN);
        assert_eq!(wcp.next_bind(), Some(BASE + 0x40));
        wcp.refuse_next(name::BIND_SETTLE_PAST);
        assert_eq!(wcp.next_bind(), None);
        // None pending: nothing is counted.
        wcp.refuse_next(name::BIND_SETTLE_PAST);
        assert_eq!(totals().3, [(name::BIND_INSIDE_RUN, 1), (name::BIND_SETTLE_PAST, 1)]);
        let mut rows = String::new();
        render_rows(&mut rows, "M", Some(1));
        assert!(rows.contains("opened_by_capture=2 accounted=2 refated=0 pass_bind_inside_run=1 pass_bind_settle_past=1"), "{rows}");
    }

    #[test]
    fn the_cuts_and_settles_at_binds_are_counted_on_the_spot_capture_row_not_the_refusal_row() {
        let _g = gate();
        spot_arm_for_test(1);
        let mut rows = String::new();
        render_rows(&mut rows, "N", Some(1));
        assert!(rows.contains(" cbinit_us=0 bind_clips=0 bind_settles=0 bind_settle_us=0"), "{rows}");
        count_bind_cut();
        count_bind_cut();
        count_bind_settle(30);
        count_bind_settle(12);
        assert_eq!(bind_totals(), (2, 2, 42));
        let mut rows = String::new();
        render_rows(&mut rows, "N", Some(1));
        assert!(rows.contains(" bind_clips=2 bind_settles=2 bind_settle_us=42"), "{rows}");
        // (WHOLE_SPOT's named counts add to its `refused`: the new counters are not tokens there.)
        assert!(rows.lines().filter(|l| l.starts_with("NPASS WHOLE_SPOT")).all(|l| !l.contains("bind_clips")), "{rows}");
        // The next window starts from zero.
        reset_counts();
        assert_eq!(bind_totals(), (0, 0, 0));
    }

    // ----- the settle span, the write set and streamout (items 1-3) -----

    #[test]
    fn the_scan_lists_every_packet_with_its_first_two_payload_words() {
        let scan = scanned(&[state(7, 9), draw(), pkt(op::NOP, &[0x55]), vec![0x8000_0000]]);
        let at = |i: u64| BASE + 4 * i;
        assert_eq!(scan.packets, [
            SpanPacket { at: at(0), header: state(7, 9)[0], first: 7, second: 9 },
            SpanPacket { at: at(3), header: draw()[0], first: 3, second: 2 },
            // One payload dword: the absent second is zero, never the next packet's header.
            SpanPacket { at: at(6), header: pkt(op::NOP, &[0x55])[0], first: 0x55, second: 0 },
            // A type 2 filler is one dword.
            SpanPacket { at: at(8), header: 0x8000_0000, first: 0, second: 0 },
        ]);
        assert_eq!(scan.kinds.len(), scan.packets.len());
        // A payload dword the CP cannot read is a window it cannot vouch for.
        let mem = words(&[state(7, 9), draw()]);
        let hole = |a: u64| if a == BASE + 8 { None } else { reader(&mem)(a) };
        assert!(scan_interval(&hole, BASE, BASE + 4 * mem.len() as u64).broken);
    }

    #[test]
    fn the_span_lists_the_packets_from_the_bind_to_the_last_member_or_nothing() {
        let scan = scanned(&[state(1, 2), draw(), nop(), draw(), nop()]);
        let (first, second) = (BASE + 12, BASE + 12 + 20);
        assert_eq!((scan.packets[1].at, scan.packets[3].at), (first, second));
        // Up to and including the last member; the packet after it is outside the span.
        assert_eq!(span_packets(&scan.packets, &[first]), &scan.packets[..2]);
        assert_eq!(span_packets(&scan.packets, &[first, second]), &scan.packets[..4]);
        // A member the scan never met, a member out of order, and no member: nothing is listed.
        assert!(span_packets(&scan.packets, &[first, BASE + 1]).is_empty());
        assert!(span_packets(&scan.packets, &[second, first]).is_empty());
        assert!(span_packets(&scan.packets, &[]).is_empty());
        assert!(span_packets(&[], &[first]).is_empty());
    }

    #[test]
    fn the_close_hands_the_walk_its_span_write_set_and_streamout_refusal() {
        use crate::gpu::images::{CheckedPlanes, Plane};
        let _g = gate();
        // The target's planes are not proven (the fake's default): no write set, named.
        let (steps, counts, _) = close_steps(|_, _| {});
        assert_eq!(steps, CLOSE_ORDER);
        assert_eq!(counts, vec![]);
        let [(packets, members, written, streamout, own, refused)] = <[EndSeen; 1]>::try_from(ENDS.take()).expect("one walk");
        // The state packet and the one draw: from the bind to the last member.
        assert_eq!((packets.iter().map(|p| p.at).collect::<Vec<_>>(), members), (vec![BASE, BASE + 12], vec![BASE + 12]));
        assert_eq!(written, Err("slot_write_set_unproven"));
        // The same write set reaches the draws' kept-words settle through the close (the name it is unproven under).
        assert_eq!(RESOLVE_WRITTEN.take(), vec![Err("slot_write_set_unproven")]);
        assert_eq!(streamout, Err("slot_streamout_unproven"));
        assert_eq!((own, refused), (vec![], Ok(())));
        // Proven planes: exactly the target's depth, stencil and HTILE ranges.
        let range = |base, len| Plane::Range { base, len };
        let planes = CheckedPlanes { depth: range(0x10_0000, 0x4000), stencil: Plane::Absent, htile: range(0x30_0000, 0x800) };
        let _ = close_steps(|_, s| s.planes = Some(planes));
        let [(_, _, written, _, _, _)] = <[EndSeen; 1]>::try_from(ENDS.take()).expect("one walk");
        assert_eq!(written, Ok(vec![(0x10_0000, 0x4000), (0x30_0000, 0x800)]));
        assert_eq!(RESOLVE_WRITTEN.take(), vec![Ok(vec![(0x10_0000, 0x4000), (0x30_0000, 0x800)])]);
    }

    #[test]
    fn fix3_a_vetoed_record_lists_no_span_and_no_own_packets_and_refuses_by_the_veto_name() {
        let _g = gate();
        // The record's veto (its own name, `clip_stamp_writes_unknown` until D154): neither list is built, the walk's end
        // carries the name, and the facts are never asked for an own list.
        let (steps, counts, _) = close_steps(|_, s| {
            s.gate = Err("clip_stamp_writes_unknown");
            s.span = Err("must_not_be_asked");
        });
        assert_eq!(steps, ["record", "walk"]);
        assert_eq!(counts, vec![("clip_stamp_writes_unknown", 1)]);
        let [(packets, members, _, streamout, own, refused)] = <[EndSeen; 1]>::try_from(ENDS.take()).expect("one walk");
        assert_eq!((packets, own), (vec![], vec![]));
        assert_eq!((members, refused, streamout), (vec![BASE + 12], Err("clip_stamp_writes_unknown"), Err("slot_streamout_unproven")));
        // A clean record whose own packets are not all protected: the span and the own list are dropped, by that name.
        let (steps, counts, _) = close_steps(|_, s| s.span = Err("own_unprotected"));
        assert_eq!((steps, counts), (vec!["record", "walk"], vec![("own_unprotected", 1)]));
        let [(packets, _, _, _, own, refused)] = <[EndSeen; 1]>::try_from(ENDS.take()).expect("one walk");
        assert_eq!((packets, own, refused), (vec![], vec![], Err("own_unprotected")));
    }

    #[test]
    fn a_proven_streamout_and_the_own_list_reach_the_walks_end_beside_the_span() {
        let _g = gate();
        let own = vec![span_own::OwnPacket { at: BASE + 12, role: span_own::OwnRole::Member { off: Ok(()), proof: None } }];
        let _ = close_steps(|_, s| s.span = Ok(span_own::OwnSpan { own: own.clone(), streamout: Ok(()) }));
        let [(packets, _, _, streamout, listed, refused)] = <[EndSeen; 1]>::try_from(ENDS.take()).expect("one walk");
        assert_eq!(packets.iter().map(|p| p.at).collect::<Vec<_>>(), vec![BASE, BASE + 12]);
        assert_eq!((streamout, listed, refused), (Ok(()), own, Ok(())));
    }

    #[test]
    fn the_bind_counts_the_set_and_load_packets_the_packets_rule_would_refuse_in_the_span() {
        let _g = gate();
        reset_counts();
        // An admitted pass: one SET before its last draw (the NOP after the draw is outside the span).
        let (_, counts, _) = close_steps(|_, _| {});
        assert_eq!(counts, vec![]);
        assert_eq!(span_writer_totals(), (1, 1, 0, 0));
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert!(rows.contains("
NPASS SPOT_SPAN_WRITERS label=A view=1 passes=1 set_writers=1 load_writers=0 load_passes=0
"), "{rows}");
        // A span with a pair load: the exact context load is admitted, so the pass goes on to its facts, and the load is
        // counted (a SET before the shadow-off CONTEXT_CONTROL is a writer, one after it is clean).
        reset_counts();
        claimed();
        let _device = defer::test_device();
        let shadow_off = pkt(op::CONTEXT_CONTROL, &[0, 0x8000_0000]);
        let mem = words(&[pkt(op::LOAD_CONTEXT_REG_INDEX, &[TABLE as u32, 0, 2]), state(1, 2), shadow_off, state(3, 4), draw(), state(5, 6)]);
        let mut port = FakePort::new();
        let source = FakeSource::new();
        let mut wcp = pending(&mem);
        let _ = walk(&mut wcp, &mut port, &source, &mem);
        assert_eq!(source.asked.get(), 1, "admission let the load through to the facts");
        assert!(totals().3.iter().all(|(why, _)| !why.starts_with("bind_admission")), "{:?}", totals().3);
        assert_eq!(span_writer_totals(), (1, 1, 1, 1));
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert!(rows.contains("passes=1 set_writers=1 load_writers=1 load_passes=1
"), "{rows}");
        let _ = defer::release();
        // A load after the last draw is outside the span but inside the scan: counted in `load_passes` only.
        reset_counts();
        count_span_writers(&scanned(&[state(1, 2), draw(), pkt(op::LOAD_SH_REG_INDEX, &[TABLE as u32, 0, 2])]));
        assert_eq!(span_writer_totals(), (1, 1, 0, 1));
        // No draw at all, a load only: no span, still a pass that holds a load (and the row prints).
        reset_counts();
        count_span_writers(&scanned(&[state(1, 2), pkt(op::LOAD_UCONFIG_REG, &[TABLE as u32, 0, 2])]));
        assert_eq!(span_writer_totals(), (0, 0, 0, 1));
        count_refusal("bind_admission_refused_unread"); // (the rows print once a pass was seen or refused)
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert!(rows.contains("passes=0 set_writers=0 load_writers=0 load_passes=1
"), "{rows}");
        // Two scans with loads count twice; a scan without one does not count.
        count_span_writers(&scanned(&[draw(), pkt(op::LOAD_CONTEXT_REG_INDEX, &[TABLE as u32, 0, 2])]));
        count_span_writers(&scanned(&[state(1, 2), draw()]));
        assert_eq!(span_writer_totals(), (2, 1, 0, 2));
        // A broken scan is not a span.
        reset_counts();
        count_span_writers(&scanned(&[state(1, 2), vec![0x4000_0000]]));
        assert_eq!(span_writer_totals(), (0, 0, 0, 0));
        // Without a draw there is no span.
        count_span_writers(&scanned(&[state(1, 2), nop()]));
        assert_eq!(span_writer_totals(), (0, 0, 0, 0));
        let mut rows = String::new();
        render_rows(&mut rows, "A", Some(1));
        assert_eq!(rows, "", "no span and no load prints no row");
    }

    #[test]
    fn the_scan_admits_only_the_exact_unpredicated_context_pair_load() {
        let _g = gate();
        let load = |opcode: u32| pkt(opcode, &[TABLE as u32, 0, 2]);
        // The exact LOAD_CONTEXT_REG_INDEX: its own kind, admitted, with draws around it.
        let ok = scanned(&[state(1, 2), load(op::LOAD_CONTEXT_REG_INDEX), draw()]);
        assert_eq!(ok.kinds, [PacketKind::State, PacketKind::PairLoad, PacketKind::Draw]);
        assert_eq!(admit(&ok), Ok(()));
        // A predicated load, a resized one, the SH and UCONFIG loads and a private NOP stay unread.
        let mut predicated = load(op::LOAD_CONTEXT_REG_INDEX);
        predicated[0] |= 1;
        let resized = pkt(op::LOAD_CONTEXT_REG_INDEX, &[TABLE as u32, 0, 2, 0]);
        let mut compute = load(op::LOAD_CONTEXT_REG_INDEX);
        compute[0] |= 2;
        for other in [predicated, resized, compute, load(op::LOAD_SH_REG_INDEX), load(op::LOAD_UCONFIG_REG), pkt(op::NOP, &[DS_MAGIC, 1])] {
            let scan = scanned(&[state(1, 2), other, draw()]);
            assert_eq!(scan.kinds[1], PacketKind::Unread);
            assert_eq!(admit(&scan), Err("bind_admission_refused_unread"));
        }
        // Off: the scan and the counter run only inside `bind`, which only runs armed. An idle `WholeCp` reads nothing.
        let reads = Cell::new(0u32);
        let counting = |_: u64| { reads.set(reads.get() + 1); Some(0u32) };
        let mut wcp: WholeCp<Vec<u32>> = WholeCp::default();
        assert!(wcp.idle());
        assert_eq!(wcp.pair_load(BASE, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &counting), None);
        assert_eq!(reads.get(), 0);
        assert_eq!(span_writer_totals(), (0, 0, 0, 0));
    }

    // ----- the close's order (fix 12) -----

    const CLOSE_ORDER: [&str; 8] = ["record", "walk", "resolve", "commit", "sampled", "hazards", "stage_sgpr", "start_part"];

    /// Runs the standard interval with `setup` and returns (the close's steps, the refusal counts, the registers restored).
    fn close_steps(setup: impl FnOnce(&mut FakePort, &mut FakeSource)) -> (Vec<&'static str>, Vec<(&'static str, u64)>, usize) {
        reset_counts();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let mut port = FakePort::new();
        let mut source = FakeSource::new();
        setup(&mut port, &mut source);
        let before = list_origin();
        let mut wcp = pending(&mem);
        let _ = walk(&mut wcp, &mut port, &source, &mem);
        let counts = totals().3;
        // (A refusal that replayed leaves the list as it was; one that arrived after the publish, with no replay, cannot.)
        if !counts.is_empty() && !port.restored.is_empty() { assert_eq!(list_origin(), before, "a refusal leaves the batch list as it was"); }
        let _ = defer::release();
        (ORDER.take(), counts, port.restored.len())
    }

    /// The one settlement the close put on the batch, and the batch it was attached for.
    fn attached() -> (u64, Box<dyn Settlement>) {
        let mut all = ATTACHED.take();
        assert_eq!(all.len(), 1, "exactly one settlement on the batch");
        all.remove(0)
    }

    const KEY: sw_feed::PassKey = sw_feed::PassKey { epoch: 1, producer: 2, bind_serial: 77 };

    #[test]
    fn the_credit_waits_for_the_batch_submit_and_commit_pass_runs_first_at_the_close() {
        let _g = gate();
        // A published pass: `commit_pass` ran first (7B's own commit, logged); the credit is NOT asked at the close. Its
        // settlement is on the batch the draws were recorded in (batch 8), and the credit has been asked nothing yet.
        let (steps, counts, restored) = close_steps(|_, s| s.credit = Some(Ok(())));
        assert_eq!((steps, counts, restored), (CLOSE_ORDER.to_vec(), vec![], 0));
        assert_eq!(CREDIT_SEEN.take(), vec![(false, true)], "the settlement was made once, after Commit(key) was logged");
        assert_eq!(sw_feed::log::take(), [Call::Commit(KEY)]);
        assert_eq!(CREDIT_EVENTS.take(), Vec::<&str>::new(), "the credit's commit and at wait for the batch");
        let (batch, settlement) = attached();
        assert_eq!(batch, 8);
        // The batch's Submitted settle: the credit's own commit, then `at` at the pass's one draw. Nothing is refused.
        settlement.settle(BatchDisposition::Submitted);
        assert_eq!(CREDIT_EVENTS.take(), ["commit", "at"]);
        assert_eq!((totals().3, WITHDRAWN.take()), (vec![], Vec::<&str>::new()));
        assert_eq!(sw_feed::log::take(), Vec::<Call>::new(), "no retire: the entry settles when the settlement is dropped");
        // The credit lives as long as the settlement (its drop settles the registry's entry).
        assert_eq!(CREDIT_EVENTS.take(), Vec::<&str>::new());
        drop(settlement);
        assert_eq!(CREDIT_EVENTS.take(), ["drop"]);
    }

    #[test]
    fn a_refusal_of_the_audit_at_the_submit_withdraws_and_retires_before_the_entry_settles_but_keeps_the_pass() {
        let _g = gate();
        // The close counts nothing: the audit has not run. The published pass stays (no replay).
        let (steps, counts, restored) = close_steps(|_, s| s.credit = Some(Err("clip_stamp_shared_writer")));
        assert_eq!((steps, counts, restored), (CLOSE_ORDER.to_vec(), vec![], 0));
        let _ = sw_feed::log::take();
        let (_, settlement) = attached();
        // A refusal of the audit (the clip bits differ, a gate of 7B's ...): counted by its name, the credit withdrawn,
        // 7B told, and only then the settlement (the credit) drops.
        settlement.settle(BatchDisposition::Submitted);
        assert_eq!(totals().3, vec![("clip_stamp_shared_writer", 1)]);
        assert_eq!(WITHDRAWN.take(), vec!["clip_stamp_shared_writer"]);
        assert_eq!(sw_feed::log::take(), [Call::Retire(KEY, Some("clip_stamp_shared_writer"))]);
        assert_eq!(CREDIT_EVENTS.take(), ["commit", "at", "withdraw"], "withdrawn before anything drops");
        drop(settlement);
        assert_eq!(CREDIT_EVENTS.take(), ["drop"]);
    }

    #[test]
    fn a_batch_that_is_not_submitted_publishes_nothing_and_withdraws_the_credit_before_it_drops() {
        let _g = gate();
        for disposition in [BatchDisposition::Failed, BatchDisposition::Discarded] {
            let (_, counts, _) = close_steps(|_, s| s.credit = Some(Ok(())));
            assert_eq!(counts, vec![]);
            let _ = (sw_feed::log::take(), CREDIT_EVENTS.take());
            let (_, settlement) = attached();
            settlement.settle(disposition);
            // No commit and no `at`: the credit is withdrawn by the pass's own name, 7B told, and counted.
            assert_eq!(CREDIT_EVENTS.take(), ["withdraw"]);
            assert_eq!(WITHDRAWN.take(), vec![name::NOT_SUBMITTED]);
            assert_eq!(sw_feed::log::take(), [Call::Retire(KEY, Some(name::NOT_SUBMITTED))]);
            assert_eq!(totals().3, vec![(name::NOT_SUBMITTED, 1)]);
            drop(settlement);
            assert_eq!(CREDIT_EVENTS.take(), ["drop"]);
            reset_counts();
        }
    }

    #[test]
    fn the_credit_is_prechecked_at_each_draws_own_cp_issue_and_not_before_nor_after() {
        let _g = gate();
        let map_gen = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        // Hand-driven: the bind opens the pass and asks nothing; the draw's issue asks once, with the draw's own packet and the
        // map generation then, and before any 7B call (no `commit_pass`, no retire).
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let (end, read) = (BASE + 4 * mem.len() as u64, reader(&mem));
        let source = FakeSource::new();
        let mut port = FakePort::new();
        let mut wcp = pending(&mem);
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        assert!(wcp.open());
        assert_eq!(PRECHECKED.take(), Vec::<(u64, u64, usize)>::new(), "the bind asks nothing");
        assert!(wcp.suppress_draw(&mut port, BASE + 12));
        assert_eq!(PRECHECKED.take(), vec![(BASE + 12, map_gen, 0)], "asked at the draw's issue, before any 7B call");
        wcp.abandon(&mut port);
        let _ = (defer::release(), sw_feed::log::take(), CREDIT_EVENTS.take());
        // The whole interval, through the close (where `commit_pass` runs): asked once, at the draw, before any 7B call.
        let (steps, counts, restored) = close_steps(|_, s| s.credit = Some(Ok(())));
        assert_eq!((steps, counts, restored), (CLOSE_ORDER.to_vec(), vec![], 0));
        assert_eq!(PRECHECKED.take(), vec![(BASE + 12, map_gen, 0)]);
        assert_eq!(sw_feed::log::take(), [Call::Commit(KEY)], "commit_pass came after the precheck");
        drop(attached());
        // No pass open (off, or between passes): the draw is not suppressed and nothing is asked.
        let mut idle: WholeCp<Vec<u32>> = WholeCp::default();
        assert!(!idle.suppress_draw(&mut FakePort::new(), BASE + 12));
        assert_eq!(PRECHECKED.take(), Vec::<(u64, u64, usize)>::new());
    }

    #[test]
    fn a_precheck_refusal_refuses_the_pass_by_its_own_name_withdraws_and_retires_it_and_it_never_commits() {
        let _g = gate();
        let why = "clip_stamp_shared_writer";
        let (steps, counts, restored) = close_steps(|_, s| { s.credit = Some(Ok(())); s.precheck = Err(why); });
        // The interval replays (once, from the bind) and the close never ran: no record walk, no commit_pass.
        assert_eq!((steps, counts, restored), (Vec::new(), vec![(why, 1)], 1));
        assert_eq!(PRECHECKED.take().len(), 1);
        assert_eq!(WITHDRAWN.take(), vec![why]);
        assert_eq!(sw_feed::log::take(), [Call::Retire(KEY, Some(why))], "retired by the refusal's name, never committed");
        assert!(ATTACHED.take().is_empty(), "no settlement: nothing was published");
    }

    #[test]
    fn an_ok_precheck_is_never_credit_the_audit_still_asks_at_in_full_after_the_commit() {
        let _g = gate();
        let (steps, counts, restored) = close_steps(|_, s| { s.credit = Some(Ok(())); s.precheck = Ok(()); });
        assert_eq!((steps, counts, restored), (CLOSE_ORDER.to_vec(), vec![], 0));
        assert_eq!(PRECHECKED.take().len(), 1);
        let (_, settlement) = attached();
        settlement.settle(BatchDisposition::Submitted);
        // The settle's own commit and `at` ran in full (the fake credit's precheck is not in this settlement).
        assert_eq!(CREDIT_EVENTS.take(), ["commit", "at"]);
        assert_eq!(totals().3, Vec::<(&'static str, u64)>::new());
    }

    #[test]
    fn a_batch_that_ended_after_the_draws_were_recorded_takes_no_settlement_and_the_pass_is_withdrawn_by_name() {
        let _g = gate();
        let (steps, counts, restored) = close_steps(|p, s| { p.be.batch_ends = true; s.credit = Some(Ok(())); });
        // The pass published and stays (no replay); the settlement was not put on the batch that is recording now.
        assert_eq!((steps, restored), (CLOSE_ORDER.to_vec(), 0));
        assert_eq!(counts, vec![(name::ISSUE_BATCH, 1)]);
        assert!(ATTACHED.take().is_empty());
        assert_eq!(WITHDRAWN.take(), vec![name::ISSUE_BATCH]);
        assert_eq!(sw_feed::log::take(), [Call::Commit(KEY), Call::Retire(KEY, Some(name::ISSUE_BATCH))]);
        // The credit never gets asked: it is dropped, withdrawn first.
        assert_eq!(CREDIT_EVENTS.take(), ["withdraw", "drop"]);
    }

    #[test]
    fn a_pass_refused_at_the_bind_after_its_facts_exist_withdraws_and_retires_by_name_before_they_drop() {
        let _g = gate();
        const GONE: &str = "rres_native_source_missing";
        reset_counts();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let mut port = FakePort::new();
        port.be.slots_gone = Some(GONE);
        let mut source = FakeSource::new();
        source.credit = Some(Ok(()));
        let _ = walk(&mut pending(&mem), &mut port, &source, &mem);
        assert_eq!(WITHDRAWN.take(), vec![GONE]);
        assert_eq!(sw_feed::log::take(), [Call::Retire(KEY, Some(GONE))]);
        assert_eq!(totals().3, vec![(GONE, 1)]);
        let _ = defer::release();
        let _ = ORDER.take();
    }

    #[test]
    fn the_bind_checks_the_native_source_only_for_a_pass_whose_layout_binds_an_image_or_a_sampler() {
        let _g = gate();
        const GONE: &str = "rres_native_source_missing";
        let mem = standard();
        // (needs_source, claims, the refusal): no image or sampler skips the check; a sampler keeps refusing by the resolver's
        // name; an unread layout refuses by its own name and never assumes buffer-only.
        for (needs, claims, refusal) in [
            (Ok(false), 1, None), (Ok(true), 0, Some(GONE)), (Err(name::LAYOUT_UNREAD), 0, Some(name::LAYOUT_UNREAD)),
        ] {
            reset_counts();
            claimed();
            let _device = defer::test_device();
            let mut port = FakePort::new();
            port.be.slots_gone = Some(GONE);
            let mut source = FakeSource::new();
            source.needs_source = needs;
            let _ = walk(&mut pending(&mem), &mut port, &source, &mem);
            assert_eq!(port.be.claims, claims, "{needs:?}");
            assert_eq!(totals().3.iter().find(|(n, _)| *n == GONE || *n == name::LAYOUT_UNREAD).map(|(n, _)| *n), refusal, "{needs:?}");
            let _ = defer::release();
            let _ = ORDER.take();
        }
    }

    #[test]
    fn an_unarmed_window_prints_no_whole_spot_counts_of_an_earlier_armed_one() {
        let _g = gate();
        spot_arm_for_test(1);
        spot_opened(1);
        spot_layers(1, &["seal_spot_identity_unread", "spot_window_cursor_unread"]);
        count_refusal(name::NOT_SERIAL);
        let mut rows = String::new();
        render_rows(&mut rows, "N", Some(1));
        assert!(rows.contains("NPASS WHOLE_SPOT label=N view=1 opened=0 published=0 replayed=0 refused=1 pass_cp_not_serial=1"), "{rows}");
        assert!(rows.contains("NPASS SPOT_CAPTURE label=N view=1"), "{rows}");
        assert!(rows.contains(" cbinit_receipts=") && rows.contains(" cbinit_us="), "{rows}");
        // A pass failing two conditions adds to both and to neither only_ bucket; one failing a single condition adds to it.
        spot_layers(1, &["seal_spot_call_unread"]);
        spot_layers(1, &[]);
        let mut rows = String::new();
        render_rows(&mut rows, "N", Some(1));
        assert!(rows.contains("NPASS SPOT_LAYERS label=N view=1 passes=3 seal_spot_call_unread=1 seal_spot_identity_unread=1 spot_window_cursor_unread=1 only_seal_spot_call_unread=1
"), "{rows}");
        // The next window is not armed for the whole pass (the report calls `set_armed(false)`): nothing of the earlier counts.
        set_armed(false, 0, 0);
        let mut rows = String::new();
        render_rows(&mut rows, "F", Some(1));
        assert!(!rows.contains("WHOLE_SPOT") && !rows.contains("SPOT_CAPTURE") && !rows.contains("SPOT_LAYERS"), "{rows}");
        // Unarmed, a seal's layers are not counted at all.
        spot_layers(1, &["seal_spot_call_unread"]);
        assert_eq!(COUNTS.lock().layer_passes, 0);
    }

    #[test]
    fn a_pass_refused_before_its_publish_never_asks_the_credit_and_withdraws_it() {
        let _g = gate();
        let (_, counts, restored) = close_steps(|_, s| {
            s.credit = Some(Ok(()));
            s.resolve_err = Some("slot_resolver_unbuilt");
        });
        assert_eq!((counts, restored), (vec![("slot_resolver_unbuilt", 1)], 1));
        assert_eq!(CREDIT_SEEN.take(), vec![], "no credit before a publish");
        assert_eq!(WITHDRAWN.take(), vec!["slot_resolver_unbuilt"]);
        let key = sw_feed::PassKey { epoch: 1, producer: 2, bind_serial: 77 };
        assert_eq!(sw_feed::log::take(), [Call::Retire(key, Some("slot_resolver_unbuilt"))], "7B's commit is never called");
    }

    #[test]
    fn the_close_resolves_after_the_record_then_commits_once_fills_sampled_hazards_then_stages_the_sgpr() {
        let _g = gate();
        let (steps, counts, restored) = close_steps(|_, _| {});
        assert_eq!(steps, CLOSE_ORDER);
        assert_eq!((counts, restored), (vec![], 0));
    }

    #[test]
    fn a_refusal_at_the_walk_stops_the_close_there_and_the_interval_replays() {
        let _g = gate();
        // The resolve refuses (the resolver is unbuilt, a read is unsettled ...): no commit, no sampled list, no hazards,
        // nothing staged or recorded.
        let (steps, counts, restored) = close_steps(|_, s| s.resolve_err = Some("slot_resolver_unbuilt"));
        assert_eq!(steps, ["record", "walk", "resolve"]);
        assert_eq!((counts, restored), (vec![("slot_resolver_unbuilt", 1)], 1));
        // The one commit refuses `slot_commit_<refusal>`: the resolve ran, nothing after it did.
        let (steps, counts, restored) = close_steps(|p, _| p.be.commit_err = Some("slot_commit_resolver_map_moved"));
        assert_eq!(steps, ["record", "walk", "resolve", "commit"]);
        assert_eq!((counts, restored), (vec![("slot_commit_resolver_map_moved", 1)], 1));
        // The hazard check runs on the committed list and before the upload: a hit stops there.
        let (steps, counts, _) = close_steps(|p, _| p.be.hazard = true);
        assert_eq!(steps, ["record", "walk", "resolve", "commit", "sampled", "hazards"]);
        assert_eq!(counts, vec![("depth_overwrite_order_unproved", 1)]);
    }

    #[test]
    fn a_resolver_with_no_native_source_refuses_at_the_bind_so_the_interval_runs_old() {
        let _g = gate();
        const GONE: &str = "rres_native_source_missing";
        reset_counts();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let mut port = FakePort::new();
        port.be.slots_gone = Some(GONE);
        let source = FakeSource::new();
        let before = list_origin();
        let mut wcp = pending(&mem);
        let trace = walk(&mut wcp, &mut port, &source, &mem);
        // Refused at the bind, by the resolver's own name: no claim, no executor pass, no suppressed draw, no replay.
        assert_eq!(totals().3, vec![(GONE, 1)]);
        assert_eq!((port.be.claims, port.restored.len()), (0, 0));
        assert!(port.be.slot.open().is_none() && !trace.steps.iter().any(|s| matches!(s, Step::Replay { .. })));
        assert_eq!(source.saw_draws.get(), 0, "no spot input was built");
        assert!(!trace.executed.is_empty(), "the old core executed the interval");
        assert_eq!(ORDER.take(), Vec::<&str>::new(), "nothing of the close ran");
        assert_eq!(list_origin(), before);
        let _ = defer::release();
        // The same pass with an available resolver opens, claims and goes on to the close (strict: the close re-checks).
        reset_counts();
        claimed();
        let _device = defer::test_device();
        let mut port = FakePort::new();
        let _ = walk(&mut pending(&mem), &mut port, &source, &mem);
        assert_eq!(port.be.claims, 1);
        let _ = defer::release();
        let _ = ORDER.take();
    }

    #[test]
    fn a_refusal_before_the_record_never_reaches_the_walk() {
        let _g = gate();
        // The room probe and the close-time attachment come first, and the read set and witnesses before them.
        let (steps, _, _) = close_steps(|_, s| s.lowered = Some(vec![(REG, 6)]));
        assert_eq!(steps, Vec::<&str>::new());
        let (steps, _, _) = close_steps(|p, _| p.be.cb = None);
        assert_eq!(steps, Vec::<&str>::new());
    }

    // ----- every refusal, by name -----

    /// Runs `mem` with `setup` applied. Returns the refusal counts. A refusal leaves the batch list as it was.
    fn refused_with(mem: &[u32], setup: impl FnOnce(&mut FakePort, &mut FakeSource)) -> Vec<(&'static str, u64)> {
        reset_counts();
        claimed();
        let _device = defer::test_device();
        let mut port = FakePort::new();
        let mut source = FakeSource::new();
        setup(&mut port, &mut source);
        let before = list_origin();
        let mut wcp = pending(mem);
        let _ = walk(&mut wcp, &mut port, &source, mem);
        assert_eq!(list_origin(), before, "a refusal leaves the batch list as it was");
        let counts = totals().3;
        let _ = defer::release();
        counts
    }

    #[test]
    fn every_refusal_of_the_flow_is_reachable_and_counted_by_name() {
        let _g = gate();
        let mem = standard();
        let one = |name: &'static str| vec![(name, 1)];
        // -- at the bind: the interval runs old, nothing was opened --
        assert_eq!(refused_with(&mem, |p, _| p.serial = Err(name::NOT_SERIAL)), one(name::NOT_SERIAL));
        assert_eq!(refused_with(&words(&[state(1, 1), release(), draw()]), |_, _| {}), one(name::WAIT_SIGNAL));
        let chained = words(&[state(1, 1), pkt(op::INDIRECT_BUFFER, &[0x2000, 0, (1 << 20) | 4]), draw()]);
        assert_eq!(refused_with(&chained, |_, _| {}), one(name::NOT_CONTIGUOUS));
        assert_eq!(refused_with(&words(&[pkt(op::WRITE_DATA, &[0, 0, 0]), draw()]), |_, _| {}).len(), 1);
        assert_eq!(refused_with(&mem, |_, s| s.refuse = Some(name::INPUTS)), one(name::INPUTS));
        // A register the CP never held does not stop the bind (the witness is taken from the registers valid then); the
        // strict compare at the close refuses it.
        assert_eq!(refused_with(&mem, |p, _| p.invalid = true), one("pass_witness_mismatch"));
        assert_eq!(refused_with(&mem, |p, _| p.be.claim_err = Some(name::CLAIM_LOST)), one(name::CLAIM_LOST));
        // -- the executor's own pass: a bind while another is open --
        assert_eq!(refused_with(&mem, |p, _| { p.be.slot.begin(1, 0, 1, Vec::new(), true).unwrap(); }), one("pass_nested"));
        // -- at the close: the interval was walked suppressed, then replayed --
        assert_eq!(refused_with(&mem, |p, _| p.be.hazard = true), one("depth_overwrite_order_unproved"));
        assert_eq!(refused_with(&mem, |_, s| s.lowered = None), one(name::READS_UNREAD));
        assert_eq!(refused_with(&mem, |_, s| s.lowered = Some(vec![(REG, 6)])), one("pass_witness_mismatch"));
        assert_eq!(refused_with(&mem, |p, _| p.be.cb = None), one(name::NO_CB));
        assert_eq!(refused_with(&mem, |p, _| p.be.finish_err = Some("handback_commit_unproved")), one("handback_commit_unproved"));
        assert_eq!(refused_with(&mem, |p, _| p.be.publish_err = Some("backing_stamp_replaced")), one("backing_stamp_replaced"));
        assert_eq!(refused_with(&mem, |_, s| s.reads_err = true), one("read_set_changed"));
        // -- hand-driven: counts the scan and the walk disagree on --
        reset_counts();
        let source = FakeSource::new();
        let end = BASE + 4 * mem.len() as u64;
        let read = reader(&mem);
        // A second draw suppressed that the scan did not count.
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        assert!(wcp.suppress_draw(&mut port, BASE + 12));
        assert!(wcp.suppress_draw(&mut port, BASE + 12));
        assert!(matches!(wcp.step(&mut port, &source, end, end, &read), Step::Replay { .. }));
        assert_eq!(totals().3, one(name::DRAW_COUNT));
        // A dispatch the scan counted and the walk did not meet.
        reset_counts();
        let with_dispatch = words(&[state(u32::from(REG), 5), dispatch(), draw()]);
        let (end, read) = (BASE + 4 * with_dispatch.len() as u64, reader(&with_dispatch));
        let mut wcp = pending(&with_dispatch);
        let mut port = FakePort::new();
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        assert!(wcp.suppress_draw(&mut port, BASE + 24));
        assert!(matches!(wcp.step(&mut port, &source, end, end, &read), Step::Replay { .. }));
        assert_eq!(totals().3, one(name::UNSUPPRESSIBLE));
        // The CP changed under the pass: not serial at the close.
        reset_counts();
        let (end, read) = (BASE + 4 * mem.len() as u64, reader(&mem));
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        assert!(wcp.suppress_draw(&mut port, BASE + 12));
        port.serial = Err(name::NOT_SERIAL);
        assert!(matches!(wcp.step(&mut port, &source, end, end, &read), Step::Replay { .. }));
        assert_eq!(totals().3, one(name::CP_CHANGED));
        // The buffer ends with the pass open (the close never came): the producer's own name.
        reset_counts();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        let short_end = BASE + 8;
        assert_eq!(wcp.step(&mut port, &source, BASE, short_end, &read), Step::Go);
        assert_eq!(wcp.step(&mut port, &source, short_end, short_end, &read), Step::Replay { at: BASE });
        assert_eq!(totals().3, one(name::UNCLOSED));
        // The CP leaves the buffer with the pass open (an error): dropped without a replay.
        reset_counts();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        wcp.abandon(&mut port);
        assert!(wcp.idle() && port.restored.is_empty());
        assert_eq!(totals().3, one(name::CP_CHANGED));
        // Every name this module adds appears in `OWN` once.
        let mut own = name::OWN.to_vec();
        own.sort_unstable();
        own.dedup();
        assert_eq!(own.len(), name::OWN.len());
    }

    #[test]
    fn a_witness_register_valid_only_at_the_draws_does_not_stop_the_bind() {
        // The CP sets the register inside the interval: the bind keeps only the registers valid then (none), the draw's
        // own compare and the strict compare at the close hold the pass to the lowering's word.
        let _g = gate();
        let mem = standard();
        let run = |lowered: u32| {
            claimed();
            let _device = defer::test_device();
            let mut source = FakeSource::new();
            source.lowered = Some(vec![(REG, lowered)]);
            let mut wcp = pending(&mem);
            let mut port = FakePort::new();
            port.unseeded = true;
            let trace = walk(&mut wcp, &mut port, &source, &mem);
            let counts = totals().3;
            reset_counts();
            let _ = defer::release();
            (trace.steps, counts)
        };
        assert_eq!(run(5), (vec![Step::Published], vec![]));
        // A lowered word the draw does not hold still refuses.
        assert_eq!(run(6).1, vec![("pass_witness_mismatch", 1)]);
    }

    const TABLE: u64 = 0x9000;

    /// A pass open at `BASE` whose facts copied the pair table at `TABLE` for the load at `BASE + 4`.
    fn with_pairs(copy: &[u32]) -> (WholeCp<Vec<u32>>, FakePort, FakeSource, Vec<u32>) {
        let mem = standard();
        let mut source = FakeSource::new();
        source.pairs = Some((BASE + 4, TABLE, copy.to_vec()));
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        let end = BASE + 4 * mem.len() as u64;
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &reader(&mem)), Step::Go);
        assert!(wcp.open());
        (wcp, port, source, mem)
    }

    #[test]
    fn a_pair_load_inside_the_pass_takes_the_copy_when_the_live_table_still_equals_it() {
        let _g = gate();
        let copy = [0x204, 7, 0x205, 8];
        let (mut wcp, _port, _source, _mem) = with_pairs(&copy);
        let live = |a: u64| copy.get(((a - TABLE) / 4) as usize).copied();
        // The copy, once the live table was re-read and equal.
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &live), Some(copy.to_vec()));
        assert_eq!(wcp.walk.as_ref().unwrap().veto, None);
        // A packet the pass holds no copy for, with no pairs: nothing to load, no veto.
        assert_eq!(wcp.pair_load(BASE + 8, op::LOAD_CONTEXT_REG_INDEX, TABLE, 0, &live), None);
        assert_eq!(wcp.walk.as_ref().unwrap().veto, None);
    }

    #[test]
    fn a_pair_load_with_pairs_and_no_copy_vetoes_the_pass_and_the_interval_replays_from_live() {
        let _g = gate();
        let copy = [0x204, 7, 0x205, 8];
        let (mut wcp, mut port, source, mem) = with_pairs(&copy);
        let (end, read) = (BASE + 4 * mem.len() as u64, reader(&mem));
        let live = |a: u64| copy.get(((a - TABLE) / 4) as usize).copied();
        // No copy for this packet (not the one the bind copied): the CP would load live, unproven values.
        assert_eq!(wcp.pair_load(BASE + 8, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &live), None);
        assert_eq!(wcp.walk.as_ref().unwrap().veto, Some(name::PAIR_UNCOPIED));
        assert_eq!(wcp.step(&mut port, &source, BASE + 8, end, &read), Step::Replay { at: BASE });
        assert!(wcp.idle());
        assert_eq!(totals().3, vec![("clip_pair_uncopied_at_use", 1)]);
        // A source that copied nothing at all gives the same answer.
        let (mut wcp, ..) = with_pairs(&copy);
        wcp.walk.as_mut().unwrap().facts = FakeSource::new().facts(&window(&mem), &mut |_| Err(name::INPUTS)).ok().unwrap();
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &live), None);
        assert_eq!(wcp.walk.as_ref().unwrap().veto, Some(name::PAIR_UNCOPIED));
        // The first veto stays: a later one does not replace it.
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_SH_REG_INDEX, TABLE, 2, &live), None);
        assert_eq!(wcp.walk.as_ref().unwrap().veto, Some(name::PAIR_UNCOPIED));
    }

    #[test]
    fn a_pair_load_whose_opcode_at_use_is_not_the_copied_context_load_vetoes_the_pass() {
        let _g = gate();
        let copy = [0x204, 7, 0x205, 8];
        let live = |a: u64| copy.get(((a - TABLE) / 4) as usize).copied();
        // The word at the packet now reads as an SH or UCONFIG load: the record booked context registers.
        for opcode in [op::LOAD_SH_REG_INDEX, op::LOAD_UCONFIG_REG, op::SET_CONTEXT_REG] {
            let (mut wcp, ..) = with_pairs(&copy);
            assert_eq!(wcp.pair_load(BASE + 4, opcode, TABLE, 2, &live), None);
            assert_eq!(wcp.walk.as_ref().unwrap().veto, Some("clip_pair_changed_at_use"));
        }
        // The copy's own header is another opcode than the CP's context load.
        for header in [pm4_hdr(op::LOAD_SH_REG_INDEX, 3, false), pm4_hdr(op::LOAD_UCONFIG_REG, 3, false)] {
            let mem = standard();
            let mut source = FakeSource::new();
            source.pairs = Some((BASE + 4, TABLE, copy.to_vec()));
            source.pair_header = header;
            let mut wcp = pending(&mem);
            let mut port = FakePort::new();
            assert_eq!(wcp.step(&mut port, &source, BASE, BASE + 4 * mem.len() as u64, &reader(&mem)), Step::Go);
            assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &live), None);
            assert_eq!(wcp.walk.as_ref().unwrap().veto, Some("clip_pair_changed_at_use"));
        }
        // An SH load with an SH copy is still refused: only the context load is ever admitted.
        let mem = standard();
        let mut source = FakeSource::new();
        source.pairs = Some((BASE + 4, TABLE, copy.to_vec()));
        source.pair_header = pm4_hdr(op::LOAD_SH_REG_INDEX, 3, false);
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        assert_eq!(wcp.step(&mut port, &source, BASE, BASE + 4 * mem.len() as u64, &reader(&mem)), Step::Go);
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_SH_REG_INDEX, TABLE, 2, &live), None);
        assert_eq!(wcp.walk.as_ref().unwrap().veto, Some("clip_pair_changed_at_use"));
        // The matching context load is taken.
        let (mut wcp, ..) = with_pairs(&copy);
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &live), Some(copy.to_vec()));
        assert_eq!(wcp.walk.as_ref().unwrap().veto, None);
    }

    #[test]
    fn a_pair_table_that_changed_since_the_bind_vetoes_the_pass_and_the_interval_replays_from_live() {
        let _g = gate();
        let copy = [0x204, 7, 0x205, 8];
        let (mut wcp, mut port, source, mem) = with_pairs(&copy);
        let end = BASE + 4 * mem.len() as u64;
        let read = reader(&mem);
        let changed = [0x204, 7, 0x205, 9];
        let live = |a: u64| changed.get(((a - TABLE) / 4) as usize).copied();
        // The live words are the CP's to load (None); the pass is vetoed and refused at the next boundary.
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &live), None);
        assert_eq!(wcp.walk.as_ref().unwrap().veto, Some("clip_pair_changed_at_use"));
        assert_eq!(wcp.step(&mut port, &source, BASE + 4, end, &read), Step::Replay { at: BASE });
        assert!(wcp.idle());
        assert_eq!(totals().3, vec![("clip_pair_changed_at_use", 1)]);
        // An unreadable live table is a change too; a different table address or count is a copy that is not this load's.
        let (mut wcp, ..) = with_pairs(&copy);
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &|_| None), None);
        assert!(wcp.walk.as_ref().unwrap().veto.is_some());
        let (mut wcp, ..) = with_pairs(&copy);
        assert_eq!(wcp.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE + 8, 2, &live), None);
        assert!(wcp.walk.as_ref().unwrap().veto.is_some());
        // Off (no pass open): nothing is copied.
        let mut idle = WholeCp::<Vec<u32>>::default();
        assert_eq!(idle.pair_load(BASE + 4, op::LOAD_CONTEXT_REG_INDEX, TABLE, 2, &live), None);
    }

    #[test]
    fn the_live_source_names_the_seal_first_and_builds_no_inputs_without_one() {
        // A window the seal never saw: the seal's own name, and the port's inputs are never built.
        let win = SealWindow { epoch: u64::MAX, producer: 1, bind_serial: 1, cb: BASE, bind: BASE, close: BASE + 8 };
        let built = Cell::new(false);
        let refused = LiveSource.facts(&win, &mut |_| { built.set(true); Err(name::INPUTS) }).err();
        assert!(refused.is_some_and(|why| why != name::INPUTS));
        assert!(!built.get());
    }

    // ----- the room probe, the window facts, the feed -----

    #[test]
    fn a_short_batch_ends_once_before_the_suffix_and_the_close_owes_that_end() {
        let _g = gate();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        port.be.sgpr_short = true;
        let trace = walk(&mut wcp, &mut port, &FakeSource::new(), &mem);
        assert_eq!(trace.steps, [Step::Published]);
        assert_eq!(port.be.room_calls, 1);
        assert_eq!(CLOSES.take()[0].room_batch_ends, 1);
        let _ = defer::release();
    }

    #[test]
    fn a_batch_end_or_a_private_recorder_inside_the_interval_is_not_proved_absent() {
        let _g = gate();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        port.be.private = true;
        let source = FakeSource::new();
        let (end, read) = (BASE + 4 * mem.len() as u64, reader(&mem));
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        port.regs[usize::from(REG)] = 5; // (the interval's state packet ran)
        assert!(wcp.suppress_draw(&mut port, BASE + 12));
        // A batch began inside the interval (the executor counted it on the open pass).
        port.be.slot.batch_begun();
        let step = wcp.step(&mut port, &source, end, end, &read);
        assert_eq!(step, Step::Published, "{:?}", totals());
        let close = CLOSES.take()[0];
        assert_eq!(close.window.closing_private, Fact::Yes);
        assert!(matches!(close.window.batch_end_unproved, Fact::Unproved(_)));
        assert!(matches!(close.window.flush_serves_wait, Fact::Unproved(_)));
        assert_eq!(close.window.seal_wait_signal_or_submit, Fact::Absent);
        let _ = defer::release();
    }

    #[test]
    fn a_read_that_changed_inside_the_interval_refuses() {
        let _g = gate();
        claimed();
        let _device = defer::test_device();
        let mem = standard();
        let source = FakeSource::new();
        let (end, read) = (BASE + 4 * mem.len() as u64, reader(&mem));
        let mut wcp = pending(&mem);
        let mut port = FakePort::new();
        assert_eq!(wcp.step(&mut port, &source, BASE, end, &read), Step::Go);
        assert!(wcp.suppress_draw(&mut port, BASE + 12));
        port.be.wgen.set(2);
        assert_eq!(wcp.step(&mut port, &source, end, end, &read), Step::Replay { at: BASE });
        assert_eq!(totals().3, [("read_set_changed", 1)]);
        let _ = defer::release();
    }

    #[test]
    fn the_window_fact_conversion_keeps_absent_and_unproved_as_they_are() {
        assert_eq!(window_fact(Fact::Absent), hb::Proved::Absent);
        assert_eq!(window_fact(Fact::Yes), hb::Proved::Yes(()));
        assert_eq!(window_fact(Fact::Unproved("x")), hb::Proved::Unproved("x"));
    }
}
