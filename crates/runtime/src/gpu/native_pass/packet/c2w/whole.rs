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
//! `Facts` is produced by `FactsSource`, and the live source refuses `pass_inputs_unproduced`: no code on this
//! branch yet produces the reader receipts (SlotPass, SlotWords, PassForms) or the accepted-entry join (the dp
//! `Input`) that the lowering needs, so an armed live run counts that refusal at every bind and the interval runs
//! old, which is the strict outcome.
//! native: pass completion on the CP. Not yet checked.
#![allow(dead_code)] // The CP hooks and the live facts source land with the producer lanes.

use super::prepare::spot::{self as prep, PacketKind, PassWindow, PreparedSpot, SgprRoom};
use crate::gpu::exec::open_pass::{DrawWitness, OpenPass, PassRefusal, ReadGen, ReadKey};
use crate::gpu::exec::{Exec, open_pass, rres::{BackingHold, depth_pass::CloseInput, handback as hb}};
use crate::gpu::images::{ImageKey, ProvenTarget};
use crate::gpu::native_pass::packet::{spot as seal, spot::SealWindow};
use crate::gpu::native_pass::sw_feed;
use crate::gpu::native_pass::direct::counts::{C2Phase, C2Price, PartPriceStart};
use crate::gpu::native_pass::report::{self, wholepass::{PassId, SetupExpected, SetupPhase, Side, Writer}};
use crate::gpu::flightrec;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op};
use ash::vk;
use parking_lot::Mutex;
use std::{collections::BTreeMap, sync::atomic::{AtomicBool, Ordering::Relaxed}};

// ---------------------------------------------------------------------------------------------
// Arming and counts

static ARMED: AtomicBool = AtomicBool::new(false);

/// The whole-pass window arming (`report` sets it for a native window armed with `whole_pass`). Off it stays false.
pub(in crate::gpu) fn set_armed(on: bool) {
    ARMED.store(on, Relaxed);
    if on { reset_counts(); }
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

    pub const OWN: [&str; 11] = [NOT_SERIAL, NOT_CONTIGUOUS, WAIT_SIGNAL, INPUTS, CP_CHANGED, READS_UNREAD, CLAIM_LOST,
        UNSUPPRESSIBLE, DRAW_COUNT, NO_CB, UNCLOSED];
}

#[derive(Default)]
struct Counts {
    opened: u64,
    published: u64,
    replayed: u64,
    refused: BTreeMap<&'static str, u64>,
}

static COUNTS: Mutex<Counts> = Mutex::new(Counts { opened: 0, published: 0, replayed: 0, refused: BTreeMap::new() });

fn reset_counts() {
    *COUNTS.lock() = Counts::default();
    SLICES.lock().clear();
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

fn count_published() { COUNTS.lock().published += 1; }

fn count_replay() { COUNTS.lock().replayed += 1; }

/// Counts a refusal by name. Armed paths only.
pub(in crate::gpu) fn count_refusal(why: &'static str) { *COUNTS.lock().refused.entry(why).or_insert(0) += 1; }

/// (opened, published, replayed, refusals by name) of this window.
pub(in crate::gpu) fn totals() -> (u64, u64, u64, Vec<(&'static str, u64)>) {
    let c = COUNTS.lock();
    (c.opened, c.published, c.replayed, c.refused.iter().map(|(n, c)| (*n, *c)).collect())
}

/// The window's whole-pass rows. Nothing off (no pass was seen). `NPASS WHOLE_SPOT` counts every outcome by name.
/// `NPASS SPOT_DEPTH` is the scored Spot depth slice row for the proof's picture check (PROOF1 line 4): one per
/// published pass, with the pass id, flip, the image's key and the draw count. `saved=0` and `pixels=unavailable`:
/// this branch has no readback of the native depth image, so the row names the slice and does not hold its pixels;
/// the scorer reads it as present but unsaved until a readback lands.
pub(in crate::gpu) fn render_rows(out: &mut String, label: &str, view: Option<u32>) {
    use std::fmt::Write;
    let (opened, published, replayed, refused) = totals();
    if opened == 0 && refused.is_empty() { return; }
    let view = view.map_or_else(|| "unknown".to_owned(), |v| v.to_string());
    let total: u64 = refused.iter().map(|(_, c)| c).sum();
    let _ = write!(out, "NPASS WHOLE_SPOT label={label} view={view} opened={opened} published={published} replayed={replayed} refused={total}");
    for (name, count) in &refused { let _ = write!(out, " {name}={count}"); }
    let _ = writeln!(out);
    for s in SLICES.lock().iter() {
        let pass = s.pass.map_or_else(|| "unknown".to_owned(), |p| p.to_string());
        let (base, format, w, h, layers) = s.key;
        let _ = writeln!(out, "NPASS SPOT_DEPTH label={label} view={view} pass_id={pass} seq={} base={base:#x} format={format} width={w} height={h} layers={layers} mip={} layer={} draws={} published=1 saved=0 pixels=unavailable", s.seq, s.mip, s.layer, s.draws);
    }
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
            2 => { at += 4; scan.kinds.push(PacketKind::Nop); continue; }
            3 => {}
            _ => { scan.broken = true; return }
        }
        let n = u64::from((h >> 16) & 0x3FFF) + 1;
        let end = at + 4 * (n + 1);
        if end > to || *budget < (n + 1) as usize { scan.broken = true; return }
        *budget -= (n + 1) as usize;
        let p = |i: u64| read(at + 4 * (1 + i));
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
    fn hazards(&self, keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal>;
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
    /// The spot input at the close (borrowed: the events and consumers live in the facts).
    /// `admitted`: every packet kind of the interval, for the boundary's own admission check.
    fn spot_input<'a>(&'a self, draws: &[DrawRegs], admitted: &'a [PacketKind]) -> Result<prep::SpotInput<'a>, &'static str>;
    /// The lowering's witness words of draw `ordinal`: (context register, word). Compared with the CP's.
    fn lowered_witness(&self, ordinal: u32) -> Option<Vec<(u16, u32)>>;
    fn sgpr_need(&self) -> usize;
    /// Appends draw `ordinal` to the held list; its position. Infallible (everything was prepared).
    fn append(&self, cb: vk::CommandBuffer, ordinal: u64, cold: bool) -> prep::DrawPos;
    /// The seal's key (the 7B feed key).
    fn key(&self) -> sw_feed::PassKey;
}

/// Where facts come from: the live source or a test's.
pub(in crate::gpu) trait FactsSource {
    fn facts(&self, win: &SealWindow) -> Result<Box<dyn Facts>, &'static str>;
}

/// The live source's refusal: the seal's own name when the capture is not whole, else `pass_inputs_unproduced`.
fn live_refusal(sealed: Result<(), &'static str>) -> &'static str {
    match sealed { Err(name) => name, Ok(()) => name::INPUTS }
}

/// The live source: the seal must be closed (named refusals from the capture), and then the producers of the
/// lowering's inputs do not exist on this branch yet, so it refuses `pass_inputs_unproduced`. Nothing is guessed.
pub(in crate::gpu) struct LiveSource;

impl FactsSource for LiveSource {
    fn facts(&self, win: &SealWindow) -> Result<Box<dyn Facts>, &'static str> {
        Err(live_refusal(seal::spot_pass(win.epoch, win.producer, win.bind_serial).map(|_| ()).map_err(seal::Refusal::name)))
    }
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
        self.occurrence = 0;
        self.pending.clear();
        let epoch = super::super::epoch();
        self.pending = seal::windows_in(epoch, addr, addr + 4 * u64::from(size));
        // (The windows are sorted by bind cursor; the CP meets them in order.)
        self.pending.reverse();
    }

    /// The next bind address of a pending pass, if any.
    pub(in crate::gpu) fn next_bind(&self) -> Option<u64> { self.pending.last().map(|w| w.bind) }

    /// The open pass's close address.
    pub(in crate::gpu) fn close_at(&self) -> Option<u64> { self.walk.as_ref().map(|w| w.close) }

    /// Drops every pending and open pass without a replay (the CP is stopping).
    pub(in crate::gpu) fn clear(&mut self) { self.pending.clear(); self.walk = None; }

    /// The loop-top check at cursor `cur` (the packet about to be fetched), in a root buffer that ends at `end`.
    /// At a pending bind: admission, claim, open (a refusal counts and leaves the interval old). At the open pass's
    /// close: the close sequence. A buffer end with the pass open: `spot_pass_unclosed`, replay.
    pub(in crate::gpu) fn step<P: Port<State = S>>(&mut self, port: &mut P, source: &dyn FactsSource, cur: u64, end: u64, read: &dyn Fn(u64) -> Option<u32>) -> Step {
        if let Some(walk) = &self.walk {
            if cur == walk.close { return self.close(port, cur); }
            if cur >= end || cur > walk.close {
                return self.abort(port, name::UNCLOSED);
            }
            return Step::Go;
        }
        while let Some(win) = self.pending.last().copied() {
            if win.bind < cur { self.pending.pop(); continue; }
            if win.bind != cur { break; }
            self.pending.pop();
            self.occurrence += 1;
            if let Some(why) = self.bind(port, source, &win, read) {
                count_refusal(why);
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
        let result = (|| -> Result<Box<Walk<S>>, &'static str> {
            port.serial()?;
            let scan = scan_interval(read, win.bind, win.close);
            admit(&scan)?;
            let facts = source.facts(win)?;
            let regs: Vec<(u32, u32)> = facts.witness_regs().iter().filter_map(|&r| port.ctx(u32::from(r)).map(|w| (u32::from(r), w))).collect();
            if regs.len() != facts.witness_regs().len() { return Err(name::READS_UNREAD); }
            let state = port.save();
            let open = u32::try_from(win.bind).unwrap_or(u32::MAX);
            let close = u32::try_from(win.close).unwrap_or(u32::MAX);
            let clear = facts.clear_expected();
            if let Some(t) = &mut timing { t.expect(clear); }
            let be = port.backend().ok_or(name::NOT_SERIAL)?;
            // The Begin (or fused BeginClear) setup operation: the backing claim and the executor's pass.
            let phase = if clear { SetupPhase::BeginClear } else { SetupPhase::Begin };
            let opened = bracket(&mut timing, phase, || {
                let hold = be.claim(&*facts)?;
                be.pass_open(win.bind_serial, open, close, regs).map_err(PassRefusal::name)?;
                Ok::<_, &'static str>(hold)
            })?;
            Ok(Box::new(Walk { key: facts.key(), id: win.bind_serial, bind: win.bind, close: win.close, state, hold: opened,
                facts, scan, draws: Vec::new(), dispatches: 0, timing: None }))
        })();
        match result {
            Ok(mut walk) => {
                count_open();
                walk.timing = timing.take();
                self.walk = Some(walk);
                None
            }
            Err(why) => {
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
        walk.draws.push(DrawRegs { ordinal, at, words });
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
                if let Ok(t) = walk.facts.target() {
                    let k = t.key;
                    note_slice(Slice { pass, seq: flightrec::accepted_sequence(), key: (k.base, k.format.as_raw(), k.width, k.height, k.layers),
                        mip: t.mip, layer: t.layer, draws: walk.draws.len() as u32 });
                }
                // After publish only: 7B may credit the clip. Same thread, before the next packet.
                sw_feed::commit_pass(walk.key);
                Step::Published
            }
            Err(why) => Self::refuse(port, walk, why),
        }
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
        if let Some(be) = port.backend() { be.pass_drop(PassRefusal::NotOpen); }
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
        if let Some(be) = port.backend() { be.pass_drop(PassRefusal::NotOpen); }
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

    // 1. The executor's pass, then hazards (F2), the read set (F3) and the witnesses.
    let t0 = tick(timing);
    let open = be.pass_take(id).map_err(PassRefusal::name)?;
    let facts_ref: &dyn Facts = &*walk.facts;
    let target = facts_ref.target()?;
    let mut keys = vec![target.key];
    keys.extend(open.draws().iter().flat_map(|d| d.reads.iter().map(|(k, _)| open_pass::pass_ops::key_of(k))));
    be.hazards(&mut keys).map_err(PassRefusal::name)?;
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
    let batch_ends = open.batches() > 1;
    let window_facts = WindowFacts {
        batch_end_unproved: if batch_ends { Fact::Unproved("a batch ended inside the interval") } else { Fact::Absent },
        closing_private: if be.private() { Fact::Yes } else { Fact::Absent },
        seal_wait_signal_or_submit: if walk.scan.wait_signal { Fact::Yes } else { Fact::Absent },
        flush_serves_wait: if batch_ends { Fact::Unproved("a mid-pass batch end is not proved a boundary one") } else { Fact::Absent },
    };
    let record = be.record(handback, hold, target)?;
    let t0 = tick(timing);
    be.leading_end();
    let room = rendering.reserve_spot(cb)?;
    let held = rendering.hold_spot(room)?;
    let finished = held.record_spot_draws(|cb, ordinal, cold| facts_ref.append(cb, ordinal, cold));
    let mut setup = 0u64;
    let done = finished.finish_spot(|cb, suffix| {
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
    done.publish_spot(|d| be.publish(&record, d))?;
    be.after_publish();
    note(timing, C2Phase::Close, t0);
    Ok(())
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
    fn hazards(&self, keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal> { self.pass_close_hazards(&[], keys) }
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
    }
}

// ---------------------------------------------------------------------------------------------
// Tests: the whole flow over fakes (no GPU, no live CP). The mini CP below walks a word stream the way `Cp::run_body`
// does at depth 1: the loop-top step, suppression of draws and dispatches while a pass is open, and a replay from the bind.

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::prepare::spot::tests as fx;
    use crate::gpu::exec::open_pass::PassSlot;
    use crate::gpu::native_pass::sw_feed::{self, Call};
    use crate::gpu::vk::defer;
    use ash::vk::Handle;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    /// The counters and the slice list are process-wide: the tests that read them run one at a time.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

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
    }

    impl FakeBe {
        fn new() -> Self {
            Self { slot: PassSlot::default(), claim_err: None, hazard: false, wgen: Cell::new(1), cb: Some(CBS[0]), sgpr_short: false,
                room_calls: 0, private: false, publish_err: None, finish_err: None, after: 0, leading: 0, claims: 0 }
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
        fn hazards(&self, keys: &mut Vec<ImageKey>) -> Result<(), PassRefusal> {
            assert!(!keys.is_empty(), "the target's key seeds the hazard check");
            if self.hazard { Err(PassRefusal::DepthOverwriteOrderUnproved) } else { Ok(()) }
        }
        fn read_gen(&self, _: &ReadKey) -> Option<ReadGen> { Some(ReadGen { lookup_gen: 1, write_gen: self.wgen.get() }) }
        fn cb(&self) -> Option<vk::CommandBuffer> { self.cb.map(vk::CommandBuffer::from_raw) }
        fn sgpr_free(&self) -> usize { if self.sgpr_short && self.room_calls == 0 { 0 } else { 1 << 20 } }
        fn room_batch(&mut self) -> Result<(), PassRefusal> { self.room_calls += 1; Ok(()) }
        fn leading_end(&mut self) { self.leading += 1; }
        fn batch(&self) -> u64 { 8 }
        fn private(&self) -> bool { self.private }
        fn record(&self, _: prep::PassRecord<(), ()>, _: Option<BackingHold>, _: ProvenTarget) -> Result<(), &'static str> { Ok(()) }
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
    }

    // -- the fake CP --
    struct FakePort {
        serial: Result<(), &'static str>,
        regs: Vec<u32>,
        restored: Vec<Vec<u32>>,
        be: FakeBe,
        /// The register file holds no valid word (the bind cannot read the witness registers).
        invalid: bool,
    }

    impl FakePort {
        fn new() -> Self {
            let mut regs = vec![0; 0x40];
            regs[usize::from(REG)] = 3;
            Self { serial: Ok(()), regs, restored: Vec::new(), be: FakeBe::new(), invalid: false }
        }
    }

    impl Port for FakePort {
        type State = Vec<u32>;
        type B = FakeBe;
        fn serial(&self) -> Result<(), &'static str> { self.serial }
        fn place(&self) -> (u32, u32) { (0, 0) }
        fn ctx(&self, index: u32) -> Option<u32> { if self.invalid { None } else { self.regs.get(index as usize).copied() } }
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
    }

    impl Facts for FakeFacts {
        fn target(&self) -> Result<ProvenTarget, &'static str> {
            let key = ImageKey { base: 0x8000, format: vk::Format::D32_SFLOAT_S8_UINT, width: 96, height: 64, levels: 1, layers: 1,
                ty3d: false, cube: false };
            Ok(ProvenTarget { key, view_key: (key.format, vk::ImageViewType::TYPE_2D, 0, 0, 0, 0, [0; 4], 0), mip: 0, layer: 0, planes: None })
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
            input.boundary = prep::Proved::Yes(prep::Boundary { bind: 20, close: 30, events: &[fx::DRAW], last_draw: fx::LAST, queue: 0,
                admission: admitted });
            Ok(input)
        }
        fn lowered_witness(&self, _: u32) -> Option<Vec<(u16, u32)>> { self.lowered.clone() }
        fn sgpr_need(&self) -> usize { 64 }
        fn append(&self, cb: vk::CommandBuffer, ordinal: u64, cold: bool) -> prep::DrawPos {
            assert!(cold);
            let device = defer::test_device();
            unsafe { device.cmd_draw_indexed(cb, 3, 1, 0, 0, ordinal as u32); }
            self.appended.borrow_mut().push(ordinal);
            prep::DrawPos { batch: 8, uses: 100 + ordinal }
        }
        fn key(&self) -> sw_feed::PassKey { self.key }
    }

    struct FakeSource {
        refuse: Option<&'static str>,
        clear: bool,
        lowered: Option<Vec<(u16, u32)>>,
        reads_err: bool,
        saw_draws: Rc<Cell<usize>>,
    }

    impl FakeSource {
        fn new() -> Self {
            Self { refuse: None, clear: true, lowered: Some(vec![(REG, 5)]), reads_err: false, saw_draws: Rc::default() }
        }
    }

    impl FactsSource for FakeSource {
        fn facts(&self, win: &SealWindow) -> Result<Box<dyn Facts>, &'static str> {
            if let Some(why) = self.refuse { return Err(why); }
            Ok(Box::new(FakeFacts { key: sw_feed::PassKey { epoch: win.epoch, producer: win.producer, bind_serial: win.bind_serial },
                clear: self.clear, lowered: self.lowered.clone(), reads_err: self.reads_err, appended: RefCell::default(),
                saw_draws: self.saw_draws.clone() }))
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
                if opcode == op::SET_CONTEXT_REG { port.regs[mem[at + 1] as usize] = mem[at + 2]; }
            }
            cur += 4 * (n + 1);
        }
        trace
    }

    fn gate() -> parking_lot::MutexGuard<'static, ()> {
        let guard = ONE_AT_A_TIME.lock();
        reset_counts();
        let _ = sw_feed::log::take();
        CLOSES.with_borrow_mut(Vec::clear);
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
        assert_eq!(close.last_draw, (8, 123));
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
        assert_eq!(refused_with(&mem, |p, _| p.invalid = true), one(name::READS_UNREAD));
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
    fn the_live_source_names_the_seal_first_then_the_missing_producers() {
        assert_eq!(live_refusal(Err("spot_pass_unclosed")), "spot_pass_unclosed");
        assert_eq!(live_refusal(Ok(())), name::INPUTS);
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
