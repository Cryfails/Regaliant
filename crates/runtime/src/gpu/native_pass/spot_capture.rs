//! Producer evidence for one Spot light, before any command is consumed.
use super::{BindTargets, Bounds, Memory, PassSlot, SPOT, dword, qword};
use super::super::readers::{PacketHeader, StreamTable, TableRefusal};
use super::super::readers::{discard_row_stream, take_row_stream};
use parking_lot::Mutex;
use super::super::sw_feed;
use std::{collections::{BTreeMap, BTreeSet, VecDeque}, sync::{Arc, OnceLock}};
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}, fence};

const SHARDS: usize = 64;
const RETAINED: usize = 64;
const OPEN: usize = 4;
const MAX_FILLS: usize = 64;
const DEPTH_TAGS: [u32; 17] = [
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e,
    0x02, 0x05, 0x2af, 0x07, 0x0b, 0x0a,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Refusal {
    TargetRecordUnread,
    EffectiveAttachmentsUnread,
    ClearIntentUnread,
    ClearPending,
    PacketConsumedUnchecked,
    SpotPassUnclosed,
    SpotCallUnread,
    SpotIdentityUnread,
    SpotCaptureCapacity,
    /// A draw of the pass could not be read as a receipt: its row chain failed a check, a read failed, or its
    /// packet needs the command buffer to grow (the grow callback is guest code that can move the packet).
    SpotDrawUnread,
}

impl Refusal {
    pub(in crate::gpu::native_pass) fn name(self) -> &'static str {
        match self {
            Self::TargetRecordUnread => "target_record_unread",
            Self::EffectiveAttachmentsUnread => "effective_attachments_unread",
            Self::ClearIntentUnread => "clear_intent_unread",
            Self::ClearPending => "clear_pending",
            Self::PacketConsumedUnchecked => "packet_consumed_unchecked",
            Self::SpotPassUnclosed => "spot_pass_unclosed",
            Self::SpotCallUnread => "spot_call_unread",
            Self::SpotIdentityUnread => "spot_identity_unread",
            Self::SpotCaptureCapacity => "spot_capture_capacity",
            Self::SpotDrawUnread => "spot_draw_unread",
        }
    }

    /// The name a closed pass this refusal kept out of the window list counts under in the whole-pass row (`seal_` and
    /// its own name: the capture's seal refused it, before the CP ever saw it).
    pub(in crate::gpu::native_pass) fn seal_name(self) -> &'static str {
        match self {
            Self::TargetRecordUnread => "seal_target_record_unread",
            Self::EffectiveAttachmentsUnread => "seal_effective_attachments_unread",
            Self::ClearIntentUnread => "seal_clear_intent_unread",
            Self::ClearPending => "seal_clear_pending",
            Self::PacketConsumedUnchecked => "seal_packet_consumed_unchecked",
            Self::SpotPassUnclosed => "seal_spot_pass_unclosed",
            Self::SpotCallUnread => "seal_spot_call_unread",
            Self::SpotIdentityUnread => "seal_spot_identity_unread",
            Self::SpotCaptureCapacity => "seal_spot_capture_capacity",
            Self::SpotDrawUnread => "seal_spot_draw_unread",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Generation {
    Ordered(u64),
    Handover(super::super::handover::Construction, u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Identity {
    pub epoch: u64,
    pub producer: u64,
    pub encoder: u64,
    pub cb: u64,
    pub mapping: u64,
    pub generation: Option<Generation>,
    pub bind_serial: u64,
}

impl Identity {
    fn current(self) -> bool {
        use super::super::{handover, order};
        match self.generation {
            Some(Generation::Ordered(saved)) => order::generation(self.epoch, self.cb)
                .is_some_and(|(live, _, _)| live == saved),
            Some(Generation::Handover(id, stamp)) => handover::unsubmitted(id, stamp),
            None => false,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct PairSlice {
    pub caller: u32,
    pub source: u64,
    pub block: u64,
    pub data_cb: u64,
    pub data_bounds: [u64; 3],
    pub arena: u64,
    pub table_at_append: u64,
    pub header_at_append: [u32; 4],
    pub capacity: u32,
    pub remaining: u32,
    pub front_cursor: u64,
    pub first_pair: u32,
    pub position: u64,
    pub pairs: Box<[[u32; 2]]>,
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) enum DepthBranch {
    Skipped,
    Owner { depth: Option<PairSlice>, companion: Option<PairSlice> },
    NullTemplate { depth: Option<PairSlice> },
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) enum ColourBranch {
    Skipped { selected: u64 },
    Emitted { selected: u64, pairs: Option<PairSlice> },
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) struct ViewportWrite {
    pub identity: Identity,
    pub words: [u32; 6],
    pub slice: Arc<PairSlice>,
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) enum ViewportBranch {
    Emitted(Option<Arc<ViewportWrite>>),
    // Wave 2 must prove the consumed predecessor and all intervening writers.
    Skipped { predecessor_candidate: Option<Arc<ViewportWrite>> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ClearRequest {
    pub encoder: u64,
    pub flags: u32,
    pub depth_bits: u32,
    pub stencil: u32,
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) struct ClearCopy {
    pub address: u64,
    pub record: [u8; 0x88],
    pub encoded_depth: u32,
    pub aspects: u32,
    pub requested: ClearBounds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ClearBounds {
    pub slices: [u32; 2],
    pub mips: [u32; 2],
}

impl ClearBounds {
    fn valid(self) -> bool { self.slices[0] <= self.slices[1] && self.mips[0] <= self.mips[1] }
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum FillResult {
    Suppressed,
    AllocationFailed,
    Emitted { position: u64, words: [u32; 5] },
    Unread,
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) struct Fill {
    pub call: u64,
    pub groups: [u32; 3],
    pub modifier: u32,
    pub returned_position: Option<u64>,
    pub result: FillResult,
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum ClearOutcome {
    NoOp,
    Fills,
    Failed,
    Partial,
}

/// The most draws one Spot pass keeps receipts for. A pass with more refuses `spot_capture_capacity`.
pub(in crate::gpu::native_pass) const MAX_SPOT_DRAWS: usize = 1024;

// Returns, as RVAs, the guard hook reads (the Spot function's calls are `CALLS`; each return is the call plus 5).
/// The consumer's call of the per-row issue function (0xab5879) returns here: the frame under the draw guard.
const ROW_RETURN: u64 = 0xab587e;
/// The consumer's returns into the Spot function, by slot: 0xa13025, 0xa1303c and 0xa1307f, each plus 5.
const SLOT_RETURNS: [(u64, u8); 3] = [(0xa1302a, 0), (0xa13041, 1), (0xa13084, 3)];
const OPTIONAL_DRAWER_RETURN: u64 = 0xa13063;
const FADE_RETURN: u64 = 0xa130c1;
/// Dwords of a DrawIndexOffset packet: header, offset + count, offset, count, initiator.
const DRAW_DWORDS: u64 = 5;

/// What the DrawIndexOffset guard (0x1d0b070 entered from 0x91440c, return 0x914411) showed at one draw of a Spot
/// pass. Every field is a read of the title's own stack and structs at that call (see the C2W round 2 draft, section 1).
/// `root` and `index` have no proven read on this path, so they are never filled here: a consumer builds
/// `Field::Unreadable` from `None`. The root setter's table (return 0xab586f) joins by the consumer frame. `pair` and
/// `header_at` are the stage headers the encoder and the command buffer both name (TRACE-C2W-UNREAD-FIELDS #1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct DrawReceipt {
    /// Unique per receipt in the process: the receipt version of a title field.
    pub serial: u64,
    /// The consumer's slot: 0, 1 or 3 (which Spot call issued the row).
    pub slot: u8,
    /// The packet's guest address: the command buffer's up cursor at the guard entry (the first of five dwords). Only
    /// a packet that was written (`emitted`) lies there.
    pub packet: u64,
    /// The guard's modifier test passed, so the title wrote the packet. False: no packet, nothing at `packet`.
    pub emitted: bool,
    pub row: u64,
    pub part: u64,
    pub technique: u32,
    pub row_flags: u32,
    pub encoder_flags: u32,
    pub primitive: u32,
    /// The draw's index offset and count, as the title's draw record holds them (`[offset, count]`).
    pub draw_range: [u32; 2],
    pub root: Option<[u32; 2]>,
    pub index: Option<[u32; 4]>,
    /// 7B's kept stream table of this draw's root call (`readers::StreamTable`), or the refusal it names. `None`:
    /// no table was looked up for the draw (the guard path never fills it; a row draw's root call has no receipt).
    pub stream: Option<Result<StreamTable, TableRefusal>>,
    /// The vertex and pixel stage headers the draw runs, decoded at the guard: `u64[E+0x1d0]` (vertex) must equal
    /// `u64[cb+0x118]`, and `u64[E+0x1c8]` (pixel; 0 means no pixel stage) `u64[cb+0xa8]`. None: a pointer pair did not
    /// agree or a header could not be decoded. Whether the headers are the programs the hardware runs is the consumer's
    /// to prove (the SH program words).
    pub pair: Option<(PacketHeader, Option<PacketHeader>)>,
    /// The guest addresses the two headers were read from, `[vertex, pixel]` (0: no pixel stage). Set with `pair`; 7B's
    /// G6 proof of the row vertex stage reads the header `H` from here.
    pub header_at: Option<[u64; 2]>,
}

/// The vertex and pixel stage headers of the guard's encoder `e` and command buffer `cb` (the pairs of encoder words
/// `0x1d0` and `0x1c8` and the buffer's copies `0x118` and `0xa8`), decoded as the walk decodes them. None when a pair
/// does not agree or a header does not decode: the draw keeps no pair, which the consumer refuses by name.
fn guard_pair(memory: &Memory<'_>, e: u64, cb: u64) -> Option<((PacketHeader, Option<PacketHeader>), [u64; 2])> {
    use super::super::readers::packet_header;
    let word = |base: u64, offset: u64| memory.read::<8>(base, offset).map(u64::from_le_bytes);
    let read = |at: u64, bytes: &mut [u8]| memory.probe(at, bytes);
    let vs_at = word(e, 0x1d0)?;
    if word(cb, 0x118)? != vs_at || vs_at == 0 { return None; }
    let ps_at = word(e, 0x1c8)?;
    if word(cb, 0xa8)? != ps_at { return None; }
    let vs = packet_header(vs_at, 2, &read, &read).ok().filter(|h| h.complete)?;
    let ps = if ps_at == 0 { None } else { Some(packet_header(ps_at, 1, &read, &read).ok().filter(|h| h.complete)?) };
    Some(((vs, ps), [vs_at, ps_at]))
}

/// The draws of one pass by form. The slot-0, fade-walk, optional-drawer and indirect-multi counts are draws the
/// lowering does not own; `unclassified` is every guard entry in the pass that none of the proven chains explains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct FormCounts {
    pub slot0: u32,
    pub fade_walks: u32,
    pub optional_drawers: u32,
    pub indirect_multi: u32,
    pub unclassified: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    Slot0,
    FadeWalk,
    OptionalDrawer,
    IndirectMulti,
    Unclassified,
}

impl FormCounts {
    fn add(&mut self, form: Form) {
        let count = match form {
            Form::Slot0 => &mut self.slot0,
            Form::FadeWalk => &mut self.fade_walks,
            Form::OptionalDrawer => &mut self.optional_drawers,
            Form::IndirectMulti => &mut self.indirect_multi,
            Form::Unclassified => &mut self.unclassified,
        };
        *count = count.saturating_add(1);
    }
}

/// The draw receipts and form counts of one open pass, in packet order.
#[derive(Debug, Default)]
pub(in crate::gpu::native_pass) struct DrawLog {
    draws: Vec<DrawReceipt>,
    forms: FormCounts,
}

#[cfg(test)]
impl DrawLog {
    /// A log of fixed receipts (a test's capture; the producer is the only other writer).
    pub(in crate::gpu::native_pass) fn fixture(draws: Vec<DrawReceipt>, forms: FormCounts) -> Self { Self { draws, forms } }
}

static RECEIPT_SERIAL: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Default)]
pub(in crate::gpu::native_pass) struct ClearCapture {
    /// The pass's draw log. It sits here, in the one capture part every constructor fills with `Default`, so the
    /// `SpotPassCapture` literals of the other modules' fixtures keep compiling; read it through
    /// `SpotPassCapture::{draws, receipt_at, forms}`.
    pub draw_log: DrawLog,
    pub request: Option<ClearRequest>,
    pub selected_record: Option<u64>,
    pub copied: Option<ClearCopy>,
    pub clamped: Option<ClearBounds>,
    pub helper_status: Option<u64>,
    pub post_status: Option<u64>,
    pub fills: Vec<Fill>,
    pub outcome: Option<ClearOutcome>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Call {
    Clear, Constants, Raster(u8), DepthStencil, Technique(u8), Slot(u8), OptionalDrawer,
    Ordinary, Fade,
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) struct CallEvent {
    pub identity: Identity,
    pub site: u64,
    pub call: Call,
    /// Raw RDI, RSI, RDX, RCX and R8 at the site. Call determines their ABI.
    pub arguments: [u64; 5],
    pub bias: Option<[u32; 2]>,
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) struct RasterStores {
    pub source: [u64; 3],
    pub override_selected: bool,
    pub bytes: [u8; 48],
}

#[derive(Debug)]
pub(in crate::gpu::native_pass) struct SpotPassCapture {
    pub identity: Identity,
    pub set: Option<[u8; 80]>,
    pub bind: PassSlot,
    pub stencil_address: Option<u64>,
    pub targets: Option<Arc<BindTargets>>,
    pub depth: Option<DepthBranch>,
    pub colours: [Option<ColourBranch>; 8],
    pub viewport: Option<ViewportBranch>,
    pub clear: ClearCapture,
    pub calls: Vec<CallEvent>,
    pub optional_drawer_taken: Option<bool>,
    pub raster: Option<RasterStores>,
    pub fade_return: Option<u64>,
    pub refusals: Vec<Refusal>,
    /// The view the capture was armed with when this pass opened (0 if it opened before `arm`).
    pub view: u64,
}

/// Per-window pass counters, summed over the shards for one epoch (see `counters`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Counters {
    /// Spot opens the capture saw.
    pub opens_seen: u64,
    /// Every CLOSE hook seen, matched or not.
    pub closes: u64,
    /// A CLOSE with no open pass, and the first one for its producer since arm. A pass that opened before the
    /// capture was armed always closes this way. It is skipped: never recorded, never a fault.
    pub skipped_in_flight: u64,
    /// A CLOSE with no open pass that is not the producer's first since arm, so no pre-arm pass can explain it.
    pub orphan_closes: u64,
    /// An open that replaced a still-open pass of the same producer (the old pass is published unclosed): its
    /// close never arrived, or never matched.
    pub passes_reopened: u64,
    /// A Spot open that could not start a pass and was dropped without a close: the shard lock was busy (the
    /// hook was dropped) or the shard already held the most open passes it can.
    pub passes_lost: u64,
    /// The most draw receipts any one Spot pass held in this window (a pass's receipts stop at `MAX_SPOT_DRAWS`).
    pub max_draws: u64,
    /// Passes that met a draw past `MAX_SPOT_DRAWS` and refused `spot_capture_capacity` (once per pass).
    pub capacity_refused: u64,
}

impl SpotPassCapture {
    fn refuse(&mut self, reason: Refusal) {
        if !self.refusals.contains(&reason) { self.refusals.push(reason); }
    }
}

// Read by the whole-pass facts (the C2W round 2 T3 lane).
#[allow(dead_code)]
impl SpotPassCapture {
    /// The pass's draw receipts, in the order the title issued the draws.
    pub(in crate::gpu::native_pass) fn draws(&self) -> &[DrawReceipt] { &self.clear.draw_log.draws }

    /// The receipt of the packet the CP sees at guest address `at`. It must equal the receipt's packet address, not
    /// lie near it; a draw that wrote no packet has none.
    pub(in crate::gpu::native_pass) fn receipt_at(&self, at: u64) -> Option<&DrawReceipt> {
        self.draws().iter().find(|draw| draw.emitted && draw.packet == at)
    }

    pub(in crate::gpu::native_pass) fn forms(&self) -> FormCounts { self.clear.draw_log.forms }

    /// Whether the pass took the wireframe override: Spot's raster source (read at 0xa12fd4) is one pointer for
    /// all three states. None when the raster source was not read.
    pub(in crate::gpu::native_pass) fn wireframe_override(&self) -> Option<bool> {
        self.raster.as_ref().map(|raster| raster.override_selected)
    }

    /// The memory mapping generation the pass was captured under.
    pub(in crate::gpu::native_pass) fn mapping(&self) -> u64 { self.identity.mapping }
}

/// One closed Spot pass's place in its command buffer: the encoder's front cursor read at the bind hook (before the
/// bind's packets) and at the fade-return hook (after the pass's last packet). The window `[bind, close)` is what the
/// CP walks between its bind and its close. Both words are guest addresses in the encoder's command buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct SealWindow {
    pub epoch: u64,
    pub producer: u64,
    pub bind_serial: u64,
    pub cb: u64,
    pub bind: u64,
    pub close: u64,
}

struct OpenPass {
    bind_cursor: Option<u64>,
    capture: SpotPassCapture,
    depth: Option<PairSlice>,
    companion: Option<PairSlice>,
    null_edge: bool,
    owner_edge: bool,
    colour_emit: Option<usize>,
    colour: Option<(usize, Option<PairSlice>)>,
    viewport_emit: bool,
    viewport: Option<Arc<ViewportWrite>>,
    bind_done: bool,
    clear_done: bool,
    pending_fill: Option<Fill>,
    raster_sources: Option<([u64; 3], bool)>,
}

#[derive(Default)]
struct Shard {
    epoch: u64,
    open: BTreeMap<u64, OpenPass>,
    closed: VecDeque<Arc<SpotPassCapture>>,
    /// The encoder's front cursor at each closed pass's bind and close: the pass's window in its command buffer
    /// (`SealWindow`), for the CP to find the pass's bind in its own stream.
    windows: VecDeque<SealWindow>,
    viewport: VecDeque<Arc<ViewportWrite>>,
    counters: Counters,
    /// Producers that have seen an open or a close since arm. A producer runs one pass at a time, so only its
    /// first close with no open can belong to a pass that was already in flight when the capture was armed.
    settled: BTreeSet<u64>,
    /// What the lock-free open table (`Slots`) last showed for this shard.
    published: Published,
}

type Published = ([[u64; 3]; OPEN], usize, u64, bool);

impl Shard {
    fn snapshot(&self) -> Published {
        let mut entries = [[0; 3]; OPEN];
        let mut n = 0;
        for (&producer, pass) in self.open.iter().take(OPEN) {
            entries[n] = [producer, pass.capture.identity.bind_serial, pass.capture.view];
            n += 1;
        }
        (entries, n, self.epoch, self.open.len() > OPEN)
    }
}

/// Lock-free mirror of one shard's open passes, for readers that must not take the shard lock. The single writer is
/// whoever holds that shard's lock (`with_shard`, `arm_in`). Readers use the sequence word as a seqlock.
#[derive(Default)]
struct Slots {
    seq: AtomicU64,
    epoch: AtomicU64,
    n: AtomicU64,
    /// Set while the shard has more open passes than `entries` holds, so the mirror is incomplete.
    overflow: AtomicU64,
    entries: [[AtomicU64; 3]; OPEN],
}

impl Slots {
    /// Publish the shard's open passes if they changed. Called with the shard lock held.
    fn sync(&self, shard: &mut Shard) {
        let now = shard.snapshot();
        if now == shard.published { return; }
        let seq = self.seq.load(Relaxed);
        self.seq.store(seq.wrapping_add(1), Relaxed);
        fence(Release);
        self.epoch.store(now.2, Relaxed);
        self.n.store(now.1 as u64, Relaxed);
        self.overflow.store(u64::from(now.3), Relaxed);
        for (slot, entry) in self.entries.iter().zip(now.0) {
            for (word, value) in slot.iter().zip(entry) { word.store(value, Relaxed); }
        }
        self.seq.store(seq.wrapping_add(2), Release);
        shard.published = now;
    }

    /// The open serial of `producer`'s pass of `view` in `epoch`. `Ok(None)` is proved absent. A concurrent write
    /// that outlasts the retries is `Torn`; a miss while the mirror is incomplete is `Overflow`.
    fn find(&self, epoch: u64, producer: u64, view: u64) -> Result<Option<u64>, OpenPassUnproved> {
        for _ in 0..64 {
            let before = self.seq.load(Acquire);
            if before & 1 != 0 { std::hint::spin_loop(); continue; }
            let (at, n) = (self.epoch.load(Relaxed), self.n.load(Relaxed) as usize);
            let overflow = self.overflow.load(Relaxed) != 0;
            let mut found = None;
            for slot in self.entries.iter().take(n.min(OPEN)) {
                if slot[0].load(Relaxed) == producer && slot[2].load(Relaxed) == view {
                    found = Some(slot[1].load(Relaxed));
                    break;
                }
            }
            fence(Acquire);
            if self.seq.load(Relaxed) == before {
                return match (at == epoch, found, overflow) {
                    (false, ..) => Ok(None),
                    (true, Some(serial), _) => Ok(Some(serial)),
                    (true, None, true) => Err(OpenPassUnproved::Overflow),
                    (true, None, false) => Ok(None),
                };
            }
        }
        Err(OpenPassUnproved::Torn)
    }
}

/// Why `open_pass` could not say yes or no.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum OpenPassUnproved {
    /// The seqlock read kept racing a writer until the retries ran out.
    Torn,
    /// The shard has more open passes than the lock-free mirror holds, so absence is not proved.
    Overflow,
}

impl Shard {
    fn publish(&mut self, mut pass: OpenPass, closed: bool) {
        if !closed { pass.capture.refuse(Refusal::SpotPassUnclosed); }
        if self.closed.len() == RETAINED { self.closed.pop_front(); }
        self.closed.push_back(Arc::new(pass.capture));
    }
}

struct Store {
    shards: [Mutex<Shard>; SHARDS],
    lost: AtomicU64,
    /// Spot opens dropped on a busy shard lock since the last arm (summed into `Counters::passes_lost`).
    dropped_opens: AtomicU64,
    armed: AtomicU64,
    view: AtomicU64,
    slots: [Slots; SHARDS],
}

impl Store {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::default()), lost: AtomicU64::new(0),
            dropped_opens: AtomicU64::new(0), armed: AtomicU64::new(0), view: AtomicU64::new(0), slots: std::array::from_fn(|_| Slots::default()),
        }
    }
}

static STORE: OnceLock<Box<Store>> = OnceLock::new();

pub(in crate::gpu::native_pass) fn install() {
    STORE.get_or_init(|| Box::new(Store::new()));
}

pub(in crate::gpu::native_pass) fn enabled(epoch: u64) -> bool {
    STORE.get().is_some() && epoch != 0 && super::epoch() == epoch
}

/// Whether a shard update ran. The whole-pass accounting names a Spot open that did not (`begin`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ran {
    Yes,
    /// The shard lock was busy: the hook was dropped.
    Busy,
    /// The shard already belongs to a later epoch.
    Stale,
    /// No store: the capture is not installed.
    Off,
}

fn with_shard(epoch: u64, producer: u64, opens_pass: bool, update: impl FnOnce(&mut Shard)) -> Ran {
    let Some(store) = STORE.get() else { return Ran::Off };
    with_shard_in(store, epoch, producer, opens_pass, update)
}

/// `opens_pass` marks a Spot open: if its hook is dropped on a busy lock, that pass is counted as lost.
fn with_shard_in(store: &Store, epoch: u64, producer: u64, opens_pass: bool, update: impl FnOnce(&mut Shard)) -> Ran {
    let at = producer as usize % SHARDS;
    let Some(mut shard) = store.shards[at].try_lock() else {
        store.lost.fetch_max(epoch, Relaxed);
        if opens_pass { store.dropped_opens.fetch_add(1, Relaxed); }
        return Ran::Busy;
    };
    if shard.epoch > epoch { return Ran::Stale; }
    if shard.epoch != epoch { *shard = Shard { epoch, ..Shard::default() }; }
    update(&mut shard);
    store.slots[at].sync(&mut shard);
    Ran::Yes
}

/// Wave 2 looks up a completed producer snapshot. Open and evicted entries fail closed.
pub(in crate::gpu::native_pass) fn spot_pass(
    epoch: u64, producer: u64, bind_serial: u64,
) -> Result<Arc<SpotPassCapture>, Refusal> {
    let store = STORE.get().ok_or(Refusal::PacketConsumedUnchecked)?;
    let shard = store.shards[producer as usize % SHARDS].try_lock().ok_or(Refusal::PacketConsumedUnchecked)?;
    if shard.epoch != epoch || store.lost.load(Relaxed) == epoch {
        return Err(Refusal::PacketConsumedUnchecked);
    }
    if shard.open.get(&producer).is_some_and(|p| p.capture.identity.bind_serial == bind_serial) {
        return Err(Refusal::SpotPassUnclosed);
    }
    shard.closed.iter().find(|p| p.identity.producer == producer && p.identity.bind_serial == bind_serial)
        .cloned().ok_or(Refusal::PacketConsumedUnchecked)
}

/// The closed Spot passes of `epoch` whose bind cursor lies in `[lo, hi)`, sorted by bind cursor. A pass whose seal
/// carries any refusal has no window (the CP never tries it), so this lists only passes the capture itself found whole.
/// Each window is returned once: it leaves the shard's list as it is returned, so a later lookup over the same range (the
/// next frame's, the cb ring reused) never finds an old frame's window again, and the shard's room is freed for new ones.
/// A window returned and not consumed is named by the whole-pass accounting (`whole::spot_found`, `spot_state`).
/// Takes each shard's lock without waiting (a busy shard contributes none: the pass runs old). Armed boots only.
pub(in crate::gpu::native_pass) fn windows_in(epoch: u64, lo: u64, hi: u64) -> Vec<SealWindow> {
    let Some(store) = STORE.get() else { return Vec::new() };
    if !enabled(epoch) { return Vec::new(); }
    windows_in_store(store, epoch, lo, hi)
}

fn windows_in_store(store: &Store, epoch: u64, lo: u64, hi: u64) -> Vec<SealWindow> {
    let mut found = Vec::new();
    for shard in &store.shards {
        let Some(mut shard) = shard.try_lock() else { super::whole::spot_event(epoch, super::whole::name::SHARD_BUSY); continue };
        if shard.epoch != epoch { continue; }
        shard.windows.retain(|w| {
            let hit = w.epoch == epoch && lo <= w.bind && w.bind < hi;
            if hit { found.push(*w); }
            !hit
        });
    }
    found.sort_by_key(|w| w.bind);
    found
}

/// A store of its own holding `windows` (all in one shard of `epoch`), for the tests of the lookup.
#[cfg(test)]
pub(in crate::gpu::native_pass) struct TestWindows(Store);

#[cfg(test)]
impl TestWindows {
    pub(in crate::gpu::native_pass) fn new(epoch: u64) -> Self {
        let store = Store::new();
        store.shards[0].lock().epoch = epoch;
        Self(store)
    }
    /// A closed pass's window, as the close queues it (the shard's list, newest last).
    pub(in crate::gpu::native_pass) fn close(&self, window: SealWindow) { self.0.shards[0].lock().windows.push_back(window); }
    pub(in crate::gpu::native_pass) fn find(&self, epoch: u64, lo: u64, hi: u64) -> Vec<SealWindow> { windows_in_store(&self.0, epoch, lo, hi) }
    pub(in crate::gpu::native_pass) fn queued(&self) -> usize { self.0.shards[0].lock().windows.len() }
}

/// A guest submit of command buffers `buffers` (address, dwords): every pass of `epoch` still open whose bind lies in
/// one of them is marked `spot_pass_unclosed` (its later close then yields no window) and returned once, for the
/// caller to publish refused to 7B. Takes each shard's lock without waiting. Armed boots only.
pub(in crate::gpu::native_pass) fn open_at_submit(epoch: u64, buffers: &[(u64, u32)]) -> Vec<sw_feed::PassKey> {
    let Some(store) = STORE.get() else { return Vec::new() };
    if !enabled(epoch) { return Vec::new(); }
    let mut keys = Vec::new();
    for shard in &store.shards {
        let Some(mut shard) = shard.try_lock() else { continue };
        if shard.epoch != epoch { continue; }
        for (producer, pass) in shard.open.iter_mut() {
            let Some(bind) = pass.bind_cursor else { continue };
            if pass.capture.refusals.contains(&Refusal::SpotPassUnclosed) { continue; }
            if buffers.iter().any(|&(addr, dwords)| addr <= bind && bind < addr + 4 * u64::from(dwords)) {
                pass.capture.refuse(Refusal::SpotPassUnclosed);
                keys.push(sw_feed::PassKey { epoch, producer: *producer, bind_serial: pass.capture.identity.bind_serial });
            }
        }
    }
    keys
}

/// The arming call: from `native_pass/report.rs`, when the capture window for `epoch` is armed with `view`.
/// Passes that open afterwards record `view`; the window's counters and the in-flight classification restart.
/// Does nothing when the capture is off.
pub(in crate::gpu::native_pass) fn arm(epoch: u64, view: u64) {
    if !enabled(epoch) { return; }
    if let Some(store) = STORE.get() { arm_in(store, epoch, view); }
}

/// The window's arming from `whole::set_armed`, before the packet window publishes its epoch (so `enabled` cannot be
/// asked yet): the capture takes the real `view`, and its counters restart. Does nothing when the capture is not installed.
pub(in crate::gpu::native_pass) fn arm_window(epoch: u64, view: u64) {
    if epoch == 0 { return; }
    if let Some(store) = STORE.get() { arm_in(store, epoch, view); }
}

/// The keys (producer, bind serial) of the passes of `epoch` still open, and of the windows still queued: what the
/// whole-pass accounting finds at the report when no CP outcome named them. Report time only (takes the shard locks).
pub(in crate::gpu::native_pass) fn pass_keys(epoch: u64) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let (mut open, mut queued) = (Vec::new(), Vec::new());
    let Some(store) = STORE.get() else { return (open, queued) };
    for shard in &store.shards {
        let shard = shard.lock();
        if shard.epoch != epoch { continue; }
        open.extend(shard.open.iter().map(|(producer, pass)| (*producer, pass.capture.identity.bind_serial)));
        queued.extend(shard.windows.iter().filter(|w| w.epoch == epoch).map(|w| (w.producer, w.bind_serial)));
    }
    (open, queued)
}

fn arm_in(store: &Store, epoch: u64, view: u64) {
    store.view.store(view, Relaxed);
    store.armed.store(epoch, Relaxed);
    store.dropped_opens.store(0, Relaxed);
    for (shard, slots) in store.shards.iter().zip(&store.slots) {
        let mut shard = shard.lock();
        if shard.epoch > epoch { continue; }
        if shard.epoch != epoch { *shard = Shard { epoch, ..Shard::default() }; }
        shard.counters = Counters::default();
        shard.settled.clear();
        slots.sync(&mut shard);
    }
}

/// This window's pass counters. All zero when the capture never ran for `epoch`.
pub(in crate::gpu::native_pass) fn counters(epoch: u64) -> Counters {
    STORE.get().map_or_else(Counters::default, |store| counters_in(store, epoch))
}

fn counters_in(store: &Store, epoch: u64) -> Counters {
    let mut sum = Counters::default();
    for shard in &store.shards {
        let shard = shard.lock();
        if shard.epoch != epoch { continue; }
        let c = shard.counters;
        sum.opens_seen += c.opens_seen;
        sum.closes += c.closes;
        sum.skipped_in_flight += c.skipped_in_flight;
        sum.orphan_closes += c.orphan_closes;
        sum.passes_reopened += c.passes_reopened;
        sum.passes_lost += c.passes_lost;
        sum.max_draws = sum.max_draws.max(c.max_draws);
        sum.capacity_refused += c.capacity_refused;
    }
    if store.armed.load(Relaxed) == epoch { sum.passes_lost += store.dropped_opens.load(Relaxed); }
    sum
}

/// The number of Spot passes still open in `epoch`: call it when the capture window disarms or the epoch ends. A
/// pass that never closed is among them. Zero when the capture never ran for `epoch`.
pub(in crate::gpu::native_pass) fn open_at_disarm(epoch: u64) -> u64 {
    STORE.get().map_or(0, |store| open_at_disarm_in(store, epoch))
}

fn open_at_disarm_in(store: &Store, epoch: u64) -> u64 {
    store.shards.iter().map(|shard| {
        let shard = shard.lock();
        if shard.epoch == epoch { shard.open.len() as u64 } else { 0 }
    }).sum()
}

/// The identity of `producer`'s seen-open Spot pass that opened under `view`: its `Identity::bind_serial`, the
/// serial `spot_pass(epoch, producer, bind_serial)` and the wave-2 record key on. `None` when the capture is off or
/// the producer has no open pass of that view (`Ok(None)`); `Err` when that cannot be proved (see
/// `OpenPassUnproved`), which a strict caller must keep apart from "no open pass". Lock-free (a seqlock read of a per-shard mirror of the open
/// passes), so a producer's draw path may call it per draw without touching the shard locks. Off cost: one
/// atomic load.
///
/// It must not take the shard lock: hooks use `try_lock` and mark the epoch lost when it fails, so a per-draw
/// lock on another thread would make captures fail. (The lock itself is never held across a hook's return, so
/// the same thread cannot hold it outside `with_shard`; there is no lock order to break.)
pub(in crate::gpu::native_pass) fn open_pass(producer: u64, view: u64) -> Result<Option<u64>, OpenPassUnproved> {
    let epoch = super::epoch();
    if epoch == 0 { return Ok(None); }
    match STORE.get() {
        Some(store) => open_pass_in(store, epoch, producer, view),
        None => Ok(None),
    }
}

fn open_pass_in(store: &Store, epoch: u64, producer: u64, view: u64) -> Result<Option<u64>, OpenPassUnproved> {
    store.slots[producer as usize % SHARDS].find(epoch, producer, view)
}

pub(super) fn lose(epoch: u64) {
    if let Some(store) = STORE.get() { store.lost.fetch_max(epoch, Relaxed); }
}

fn generation(epoch: u64, cb: u64, memory: &Memory<'_>) -> Option<Generation> {
    use super::super::{handover, order, span};
    if let Some((generation, _, _)) = order::generation(epoch, cb) {
        Some(Generation::Ordered(generation))
    } else if handover::tracking() {
        let bounds = Bounds::read(memory, cb).ok()?;
        let (id, stamp) = handover::confirm(cb, bounds.begin..bounds.end, span::capture_generation())?;
        Some(Generation::Handover(id, stamp))
    } else {
        None
    }
}

pub(super) fn begin(epoch: u64, producer: u64, encoder: u64, serial: u64, memory: &Memory<'_>) {
    let cb = memory.u64(encoder, 0);
    let identity = Identity {
        epoch, producer, encoder, cb: cb.unwrap_or(0), mapping: memory.mapping, bind_serial: serial,
        generation: cb.and_then(|cb| generation(epoch, cb, memory)),
    };
    let store = STORE.get();
    let view = store.filter(|s| s.armed.load(Relaxed) == epoch).map_or(0, |s| s.view.load(Relaxed));
    let bind_cursor = cb.and_then(|cb| Bounds::read(memory, cb).ok()).map(|b| b.cursor);
    // The whole-pass accounting (armed window only): this open is one pass the capture saw; a hook that never ran names it.
    let counting = super::whole::spot_counting(epoch);
    if counting { super::whole::spot_opened(epoch); }
    let ran = with_shard(epoch, producer, true, |shard| {
        open_in(shard, epoch, producer, identity, view);
        if let Some(open) = shard.open.get_mut(&producer) { open.bind_cursor = bind_cursor; }
    });
    if counting {
        use super::whole::name;
        let lost = match ran {
            Ran::Yes => return,
            Ran::Busy => name::OPEN_BUSY,
            Ran::Stale => name::OPEN_STALE,
            Ran::Off => name::OPEN_NO_STORE,
        };
        super::whole::spot_drop(epoch, producer, serial, lost);
    }
}

fn open_in(shard: &mut Shard, epoch: u64, producer: u64, identity: Identity, view: u64) {
    if let Some(previous) = shard.open.remove(&producer) {
        shard.counters.passes_reopened += 1;
        // (A pass the submit cut marked was named `spot_pass_unclosed` there.)
        if !previous.capture.refusals.contains(&Refusal::SpotPassUnclosed) {
            super::whole::spot_drop(epoch, producer, previous.capture.identity.bind_serial, super::whole::name::REOPENED);
        }
        shard.publish(previous, false);
    }
    if shard.open.len() == OPEN {
        shard.counters.passes_lost += 1;
        super::whole::spot_drop(epoch, producer, identity.bind_serial, super::whole::name::OPEN_CAP);
        lose(epoch);
        return;
    }
    let mut open = OpenPass::new(identity);
    open.capture.view = view;
    shard.counters.opens_seen += 1;
    shard.settled.insert(producer);
    shard.open.insert(producer, open);
}

pub(super) fn bind(
    epoch: u64, producer: u64, pass: PassSlot, set: Option<[u8; 80]>,
    stencil_address: Option<u64>, targets: Option<Arc<BindTargets>>,
) {
    with_shard(epoch, producer, false, |shard| {
        let Some(open) = shard.open.get_mut(&producer) else { return };
        let target_unread = pass.valid & 1 == 0 || set.is_none()
            || pass.depth != 0 && (stencil_address.is_none() || targets.as_ref().and_then(|t| t.registers).is_none());
        if open.capture.identity.bind_serial != pass.serial || pass.bind_rva != SPOT {
            open.capture.refuse(Refusal::SpotIdentityUnread);
            // (Not stored: the bind is not this pass's. The target condition is still counted, for the seal's layers.)
            if target_unread { open.capture.refuse(Refusal::TargetRecordUnread); }
            return;
        }
        if target_unread {
            open.capture.refuse(Refusal::TargetRecordUnread);
        }
        open.capture.set = set;
        open.capture.bind = pass;
        open.capture.stencil_address = stencil_address;
        open.capture.targets = targets;
    });
}

impl OpenPass {
    fn new(identity: Identity) -> Self {
        let mut capture = SpotPassCapture {
            identity, set: None, bind: PassSlot::default(), stencil_address: None, targets: None,
            depth: None, colours: std::array::from_fn(|_| None), viewport: None, clear: ClearCapture::default(),
            calls: Vec::new(), optional_drawer_taken: None, raster: None, fade_return: None, refusals: Vec::new(), view: 0,
        };
        if identity.generation.is_none() { capture.refuse(Refusal::SpotIdentityUnread); }
        Self {
            bind_cursor: None, capture, depth: None, companion: None, null_edge: false, owner_edge: false, colour_emit: None, colour: None, viewport_emit: false,
            viewport: None, bind_done: false, clear_done: false, pending_fill: None, raster_sources: None,
        }
    }

    fn depth_done(&mut self) {
        let capture = &mut self.capture;
        let branch = if self.null_edge {
            DepthBranch::NullTemplate { depth: self.companion.take() }
        } else if self.owner_edge {
            DepthBranch::Owner { depth: self.depth.take(), companion: self.companion.take() }
        } else {
            capture.refuse(Refusal::EffectiveAttachmentsUnread);
            DepthBranch::Skipped
        };
        if !match &branch {
            DepthBranch::Skipped => true,
            DepthBranch::Owner { depth: Some(depth), companion: Some(companion) } => {
                capture.bind.depth != 0 && companion.pairs.len() == 1
                    && capture.targets.as_ref().and_then(|t| t.registers).is_some_and(|words|
                        depth.pairs.iter().map(|p| p[0]).eq(DEPTH_TAGS)
                            && depth.pairs.iter().enumerate().all(|(i, pair)|
                                *pair == [dword(&words, i * 8), dword(&words, i * 8 + 4)]))
            }
            DepthBranch::NullTemplate { depth: Some(depth) } => {
                capture.bind.depth == 0 && depth.pairs.iter().map(|p| p[0]).eq(DEPTH_TAGS)
            }
            _ => false,
        } {
            capture.refuse(Refusal::TargetRecordUnread);
        }
        if capture.depth.replace(branch).is_some() { capture.refuse(Refusal::SpotCallUnread); }
        self.bind_done = true;
    }

    fn colour_done(&mut self, index: usize, selected: u64) {
        let branch = if self.colour_emit.take() == Some(index) {
            let pairs = self.colour.take().filter(|(slot, _)| *slot == index).and_then(|(_, pairs)| pairs);
            if pairs.is_none() { self.capture.refuse(Refusal::TargetRecordUnread); }
            ColourBranch::Emitted { selected, pairs }
        } else {
            self.capture.refuse(Refusal::EffectiveAttachmentsUnread);
            ColourBranch::Skipped { selected }
        };
        if self.capture.bind.valid & 1 != 0 && let Some((&owner, info)) =
            self.capture.bind.colours.get(index).zip(self.capture.bind.owners.get(index))
        {
            let offset = if self.capture.bind.set_flags & 1 == 0 { 0xdc } else { 0x15c };
            let expected = if owner != 0 && info.usage | 2 == 3 { owner.checked_add(offset) } else { Some(0) };
            if expected != Some(selected) { self.capture.refuse(Refusal::EffectiveAttachmentsUnread); }
        }
        if self.capture.colours.get_mut(index).is_none_or(|slot| slot.replace(branch).is_some()) {
            self.capture.refuse(Refusal::SpotCallUnread);
        }
    }

    fn viewport_done(&mut self, candidate: Option<Arc<ViewportWrite>>) {
        let branch = if self.viewport_emit {
            if self.viewport.is_none() { self.capture.refuse(Refusal::EffectiveAttachmentsUnread); }
            ViewportBranch::Emitted(self.viewport.take())
        } else {
            self.capture.refuse(Refusal::EffectiveAttachmentsUnread);
            ViewportBranch::Skipped { predecessor_candidate: candidate }
        };
        if self.capture.viewport.replace(branch).is_some() { self.capture.refuse(Refusal::SpotCallUnread); }
    }

    fn finish_clear(&mut self) {
        let clear = &self.capture.clear;
        let emitted = clear.fills.iter().any(|f| matches!(f.result, FillResult::Emitted { .. }));
        let failed_fill = clear.fills.iter().any(|f| f.result == FillResult::AllocationFailed);
        let helper_failed = clear.helper_status.is_some_and(|s| s as u32 != 0);
        let unsupported = clear.request.is_none_or(|r| r.flags != 2 || r.depth_bits != 1.0f32.to_bits() || r.stencil != 0);
        let incomplete = clear.post_status.is_none() || clear.selected_record.is_none() || self.pending_fill.is_some()
            || clear.fills.iter().any(|f| f.result == FillResult::Unread)
            || (clear.selected_record != Some(0) && (clear.copied.is_none() || clear.helper_status.is_none()))
            || (clear.copied.is_some() && !helper_failed && clear.clamped.is_none());
        if unsupported || incomplete { self.capture.refuse(Refusal::ClearIntentUnread); }
        if unsupported || incomplete || self.clear_done { return; }
        self.capture.clear.outcome = Some(match (emitted, failed_fill || helper_failed) {
            (false, false) => ClearOutcome::NoOp,
            (true, false) => ClearOutcome::Fills,
            (false, true) => ClearOutcome::Failed,
            (true, true) => ClearOutcome::Partial,
        });
        if failed_fill || helper_failed {
            self.capture.refuse(Refusal::ClearIntentUnread);
        }
        self.clear_done = true;
    }

    fn call(&mut self, site: u64, call: Call, arguments: [u64; 5], bias: Option<[u32; 2]>) {
        if self.capture.calls.len() == CALLS.len()
            || self.capture.calls.last().is_some_and(|last| last.site >= site)
        {
            self.capture.refuse(Refusal::SpotCallUnread);
            return;
        }
        self.capture.calls.push(CallEvent { identity: self.capture.identity, site, call, arguments, bias });
    }

    fn close(&mut self, at: u64) {
        self.capture.fade_return = Some(at);
        if !self.bind_done || self.capture.colours.iter().any(Option::is_none) || self.capture.viewport.is_none() {
            self.capture.refuse(Refusal::EffectiveAttachmentsUnread);
        }
        if !self.clear_done { self.capture.refuse(Refusal::ClearPending); }
        if self.capture.raster.is_none() || self.capture.optional_drawer_taken.is_none() || !CALLS.iter().filter(|(_, call)| *call != Call::OptionalDrawer)
            .map(|(site, _)| *site).eq(self.capture.calls.iter().filter(|e| e.call != Call::OptionalDrawer).map(|e| e.site))
        {
            self.capture.refuse(Refusal::SpotCallUnread);
        }
    }
}

const CALLS: [(u64, Call); 16] = [
    (0xa12ef4, Call::Clear), (0xa12efe, Call::Constants), (0xa12f27, Call::Raster(0)),
    (0xa12f55, Call::Raster(1)), (0xa12f83, Call::Raster(2)), (0xa12ffc, Call::DepthStencil),
    (0xa13008, Call::Technique(0)), (0xa13025, Call::Slot(0)), (0xa1303c, Call::Slot(1)),
    (0xa1305e, Call::OptionalDrawer), (0xa13063, Call::Technique(12)), (0xa1307f, Call::Slot(3)),
    (0xa13084, Call::Technique(0)), (0xa1309c, Call::Ordinary), (0xa130a1, Call::Technique(12)),
    (0xa130bc, Call::Fade),
];
const CLOSE: u64 = 0xa130c1;

fn append_slice(
    memory: &Memory<'_>, caller: u32, cb: u64, source: u64, count: u32,
) -> Option<PairSlice> {
    if count == 0 || count > 38 || source == 0 || source & 3 != 0 { return None; }
    let state = memory.read::<0x50>(cb, 0x200)?;
    let data_cb = qword(&state, 0);
    let block = qword(&state, 0x18);
    let arena = qword(&state, 0x20);
    let remaining = dword(&state, 0x3c);
    let capacity = dword(&state, 0x4c);
    if capacity > i32::MAX as u32 { return None; }
    let end_pair = capacity.checked_sub(remaining)?;
    let first_in_arena = end_pair.checked_sub(count)?;
    let position = arena.checked_add(u64::from(first_in_arena) * 8)?;
    let data = memory.read::<32>(data_cb, 0)?;
    let data_bounds = [qword(&data, 0), qword(&data, 8), qword(&data, 24)];
    let [data_begin, data_end, data_back] = data_bounds;
    let front = Bounds::read(memory, cb).ok()?;
    if (block | arena | data_begin | data_end | data_back) & 3 != 0 || data_begin == 0
        || !(data_begin <= data_back && data_back <= arena && arena.checked_add(u64::from(capacity) * 8)? <= data_end)
        || !(front.begin <= block && block.checked_add(16)? <= front.cursor)
    {
        return None;
    }
    let header = memory.read::<16>(block, 0)?;
    let header_at_append = std::array::from_fn(|i| dword(&header, i * 4));
    let table_at_append = qword(&header, 4);
    let table_offset = table_at_append.checked_sub(arena)?;
    if header_at_append[0] != 0xc002_9f00 || table_offset & 7 != 0 {
        return None;
    }
    let first_pair = first_in_arena.checked_sub(u32::try_from(table_offset / 8).ok()?)?;
    if first_pair.checked_add(count)? != header_at_append[3] {
        return None;
    }
    let mut bytes = [0; 38 * 8];
    memory.probe(position, &mut bytes[..count as usize * 8])?;
    let pairs = bytes[..count as usize * 8].chunks_exact(8)
        .map(|pair| [dword(pair, 0), dword(pair, 4)]).collect();
    Some(PairSlice { caller, source, block, data_cb, data_bounds, arena, table_at_append,
        header_at_append, capacity, remaining, front_cursor: front.cursor, first_pair, position, pairs })
}

fn viewport_write(identity: Identity, slice: PairSlice) -> Option<Arc<ViewportWrite>> {
    let mut words = [0; 6];
    for (i, word) in words.iter_mut().enumerate() {
        let tag = 0x10f + i as u32;
        let mut matches = slice.pairs.iter().filter(|pair| pair[0] == tag);
        *word = matches.next()?[1];
        if matches.next().is_some() { return None; }
    }
    Some(Arc::new(ViewportWrite { identity, words, slice: Arc::new(slice) }))
}

fn append(shard: &mut Shard, producer: u64, regs: &[u64; 16], memory: &Memory<'_>, image: u64) {
    let caller = super::title_rva(memory, regs[5].checked_add(8), image);
    let (Some(cb), source, count) = (regs[3].checked_sub(0x1f8), regs[15], regs[14] as u32) else { return };
    let open = shard.open.get_mut(&producer);
    if matches!(caller, 0x911f3c | 0x1d21a60 | 0x1d226d6) {
        let expected = if caller == 0x1d226d6 { 38 } else { 16 };
        if count != expected { return; }
        let identity = match open.as_ref().map(|p| p.capture.identity).filter(|id| id.cb == cb) {
            Some(id) => id,
            None => Identity { epoch: shard.epoch, producer, encoder: 0, cb, mapping: memory.mapping, bind_serial: 0,
                generation: generation(shard.epoch, cb, memory) },
        };
        let write = append_slice(memory, caller, cb, source, count).and_then(|slice| viewport_write(identity, slice));
        if caller == 0x911f3c && let Some(open) = open && !open.bind_done && identity == open.capture.identity {
            open.viewport = write.clone();
        }
        // Keep a candidate only from a live construction. The cache itself is never a source of viewport words.
        shard.viewport.retain(|prior| prior.identity.cb != cb || prior.identity.producer != producer);
        if identity.generation.is_some() && let Some(write) = write {
            if shard.viewport.len() == OPEN { shard.viewport.pop_front(); }
            shard.viewport.push_back(write);
        }
        return;
    }
    let Some(open) = open.filter(|open| !open.bind_done) else { return };
    if !matches!(caller, 0x9125a3 | 0x912655 | 0x912827) { return; }
    let expected = match caller {
        0x9125a3 => 17,
        0x912655 if open.null_edge => 17,
        0x912655 => 1,
        _ => 16,
    };
    let pairs = (cb == open.capture.identity.cb && count == expected).then(||
        append_slice(memory, caller, cb, source, count)).flatten();
    if pairs.is_none() { open.capture.refuse(Refusal::TargetRecordUnread); }
    match caller {
        0x9125a3 => open.depth = pairs,
        0x912655 => open.companion = pairs,
        _ => {
            if let Some(slot) = open.colour_emit { open.colour = Some((slot, pairs)); }
            else { open.capture.refuse(Refusal::SpotCallUnread); }
        }
    }
}

fn fill_return(open: &mut OpenPass, at: u64, position: u64, memory: &Memory<'_>) {
    let Some(mut fill) = open.pending_fill.take() else { return };
    if !matches!((fill.call, at),
        (0x1d20f2e | 0x1d2103e | 0x1d212e4, 0x1d20cd8)
        | (0x1d21329, 0x1d2132e) | (0x1d2137c, 0x1d21381)
        | (0x1d27dda, 0x1d27ddf) | (0x1d23789, 0x1d2378e))
    {
        open.pending_fill = Some(fill);
        return;
    }
    fill.returned_position = Some(position);
    fill.result = match (fill.modifier & 1 != 0, position) {
        (false, 0) => FillResult::Suppressed,
        (true, 0) => FillResult::AllocationFailed,
        (true, _) if position & 3 == 0 => memory.read::<20>(position, 0).map_or(FillResult::Unread, |bytes| {
            let words = std::array::from_fn(|i| dword(&bytes, i * 4));
            if words[0] == 0xc003_1502 && words[1..4] == fill.groups
                && words[4] == (fill.modifier & 0xa038) | 0x41 {
                FillResult::Emitted { position, words }
            } else { FillResult::Unread }
        }),
        _ => FillResult::Unread,
    };
    if open.capture.clear.fills.len() == MAX_FILLS {
        open.capture.refuse(Refusal::SpotCaptureCapacity);
        open.capture.refuse(Refusal::ClearIntentUnread);
    } else {
        open.capture.clear.fills.push(fill);
    }
}

pub(in crate::gpu::native_pass) fn hook(
    epoch: u64, site: u64, regs: &[u64; 16], rsp: Option<u64>, clear: Option<ClearRequest>, bias: Option<[u32; 2]>,
) {
    if !enabled(epoch) { return; }
    let Some(producer) = super::super::span::producer() else { lose(epoch); return };
    let memory = Memory::current();
    let image = crate::jobidle::image_base();
    with_shard(epoch, producer, false, |shard| {
        observe(shard, producer, site, regs, rsp, clear, bias, &memory, image, Identity::current);
    });
}

fn observe(
    shard: &mut Shard, producer: u64, site: u64, regs: &[u64; 16], rsp: Option<u64>,
    clear: Option<ClearRequest>, bias: Option<[u32; 2]>, memory: &Memory<'_>, image: u64,
    identity_current: impl Fn(Identity) -> bool,
) {
    if site == 0x1d18444 { append(shard, producer, regs, memory, image); return; }
    let Some(open) = shard.open.get_mut(&producer) else {
        if site == CLOSE {
            shard.counters.closes += 1;
            if shard.settled.insert(producer) { shard.counters.skipped_in_flight += 1; }
            else { shard.counters.orphan_closes += 1; }
        }
        return;
    };
    let identity = open.capture.identity;
    let cb = identity.cb;
    let encoder = identity.encoder;
    if identity.mapping != memory.mapping {
        open.capture.refuse(Refusal::SpotIdentityUnread);
    }
    match site {
        0x911f07 | 0x911f72 if !open.bind_done && regs[3] == encoder => {
            if super::title_rva(memory, regs[5].checked_add(8), image) != 0x912486 { return; }
            if site == 0x911f07 {
                open.viewport_emit = true;
            } else {
                let candidate = shard.viewport.iter().rev().find(|write| {
                    write.identity.producer == producer && write.identity.cb == cb
                        && identity.generation.is_some() && write.identity.generation == identity.generation
                }).cloned();
                open.viewport_done(candidate);
            }
        }
        0x912839 if !open.bind_done && regs[3] == encoder => {
            let ret = super::title_rva(memory, regs[5].checked_add(8), image);
            const RETS: [u32; 8] = [0x912497, 0x9124ab, 0x9124bf, 0x9124d3, 0x9124e7, 0x9124fb, 0x91250f, 0x91251f];
            let index = regs[13] as usize;
            if RETS.get(index) == Some(&ret) { open.colour_done(index, regs[15]); }
        }
        0x91281a if !open.bind_done && regs[3] == encoder => open.colour_emit = Some(regs[13] as usize),
        0x912558 if !open.bind_done && regs[14] == encoder => open.owner_edge = true,
        0x912604 if !open.bind_done && regs[14] == encoder => open.null_edge = true,
        0x912668 if !open.bind_done && regs[14] == encoder => open.depth_done(),
        0x9133f0 => {
            if super::title_rva(memory, rsp, image) != 0xa12ef9 { return; }
            if clear.is_none_or(|request| request.encoder != encoder) {
                open.capture.refuse(Refusal::ClearIntentUnread);
            }
            open.capture.clear.request = clear;
            open.call(0xa12ef4, Call::Clear, [regs[7], regs[6], regs[2], regs[1], regs[8]], None);
        }
        0x91342e if regs[3] == encoder && open.capture.clear.request.is_some() && !open.clear_done => {
            open.capture.clear.selected_record = Some(regs[0]);
            let selected = if open.capture.bind.depth == 0 { Some(0) }
                else { open.capture.bind.depth.checked_add(0x1dc) };
            if Some(regs[0]) != selected { open.capture.refuse(Refusal::EffectiveAttachmentsUnread); }
        }
        0x91350f if open.capture.clear.request.is_some() && !open.clear_done => {
            let copy = (|| {
                if regs[7] != cb { return None; }
                let record = memory.read::<0x88>(regs[6], 0)?;
                let mips = memory.read::<16>(rsp?, 0)?;
                let requested = ClearBounds {
                    slices: [regs[8] as u32, regs[9] as u32],
                    mips: [dword(&mips, 0), dword(&mips, 8)],
                };
                let copy = ClearCopy { address: regs[6], encoded_depth: dword(&record, 0x7c),
                    record, aspects: regs[2] as u32, requested };
                (requested.valid() && copy.aspects == 1 && copy.encoded_depth == 0).then_some(copy)
            })();
            if copy.is_none() { open.capture.refuse(Refusal::ClearIntentUnread); }
            open.capture.clear.copied = copy;
        }
        0x1d25449 if open.capture.clear.copied.as_ref().is_some_and(|copy| copy.address == regs[13]) => {
            let bounds = ClearBounds { slices: [regs[14] as u32, regs[7] as u32], mips: [regs[9] as u32, regs[8] as u32] };
            if bounds.valid() {
                open.capture.clear.clamped = Some(bounds);
                let record = &open.capture.clear.copied.as_ref().unwrap().record;
                let range = dword(record, 0x5c);
                let expected = ClearBounds {
                    slices: [range & 0x1fff, ((range >> 13) & 0x7ff) | ((range >> 19) & 0x1800)],
                    mips: [(range >> 26) & 15, (dword(record, 4) >> 16) & 15],
                };
                if expected != bounds { open.capture.refuse(Refusal::ClearIntentUnread); }
            }
            else { open.capture.refuse(Refusal::ClearIntentUnread); }
        }
        0x91351c if open.capture.clear.copied.is_some() && !open.clear_done => {
            open.capture.clear.helper_status = Some(regs[0]);
        }
        0x913a8a if regs[3] == encoder && open.capture.clear.request.is_some() && !open.clear_done => {
            open.capture.clear.post_status = Some(regs[0]);
        }
        0xa12ef9 => open.finish_clear(),
        0x1d20f2e | 0x1d2103e | 0x1d212e4 | 0x1d21329 | 0x1d2137c | 0x1d27dda | 0x1d23789
            if open.capture.clear.request.is_some() && !open.clear_done =>
        {
            if regs[7] != cb || open.pending_fill.is_some() {
                open.capture.refuse(Refusal::ClearIntentUnread);
            }
            open.pending_fill = Some(Fill { call: site, groups: [regs[6] as u32, regs[2] as u32, regs[1] as u32],
                modifier: regs[8] as u32, returned_position: None, result: FillResult::Unread });
        }
        0x1d20cd8 | 0x1d2132e | 0x1d21381 | 0x1d27ddf | 0x1d2378e =>
            fill_return(open, site, regs[0], memory),
        0xa12fd4 => {
            let source = [regs[1], regs[7], regs[8]];
            if regs[0] != encoder { open.capture.refuse(Refusal::SpotIdentityUnread); }
            let override_selected = source == [source[0]; 3];
            let locals = [0x40, 0x50, 0x60].map(|off| regs[5].checked_sub(off));
            if source[0] != 0 && (override_selected || source.map(Some) == locals) {
                open.raster_sources = Some((source, override_selected));
            } else {
                open.capture.refuse(Refusal::SpotCallUnread);
            }
        }
        CLOSE => {
            if memory.u64(regs[3], 0) != Some(encoder) || memory.u64(encoder, 0) != Some(cb)
                || !identity_current(identity)
            {
                open.capture.refuse(Refusal::SpotIdentityUnread);
            }
            open.close(site);
            let close_cursor = Bounds::read(memory, cb).ok().map(|b| b.cursor);
            let pass = shard.open.remove(&producer).unwrap();
            count_layers(&pass, close_cursor);
            if let (Some(bind), Some(close)) = (pass.bind_cursor, close_cursor)
                && bind <= close && pass.capture.refusals.is_empty()
            {
                if shard.windows.len() == RETAINED {
                    if let Some(old) = shard.windows.pop_front() { super::whole::spot_evicted(identity.epoch, &old); }
                }
                shard.windows.push_back(SealWindow { epoch: identity.epoch, producer, bind_serial: identity.bind_serial, cb, bind, close });
            } else {
                count_no_window(&pass, close_cursor);
            }
            // The 7B feed (producer side, at the seal): whole, or refused by the capture's first refusal.
            let key = sw_feed::PassKey { epoch: identity.epoch, producer, bind_serial: identity.bind_serial };
            match pass.capture.refusals.first() {
                None => sw_feed::publish_pass(key),
                Some(why) => sw_feed::publish_refused(key, why.name()),
            }
            shard.publish(pass, true);
            shard.counters.closes += 1;
        }
        _ => {
            let Some(call) = CALLS.iter().find_map(|&(at, call)| (at == site).then_some(call))
                else { return };
            if memory.u64(encoder, 0) != Some(cb) || !identity_current(identity) {
                open.capture.refuse(Refusal::SpotIdentityUnread);
            }
            if matches!(call, Call::Raster(_)) && bias.is_none() { open.capture.refuse(Refusal::SpotCallUnread); }
            if call == Call::OptionalDrawer {
                if regs[2] == 0 { open.capture.refuse(Refusal::SpotCallUnread); }
                open.capture.optional_drawer_taken = Some(true);
            } else if site == 0xa13063 && open.capture.optional_drawer_taken.is_none() {
                if regs[2] == 0 {
                    open.capture.optional_drawer_taken = Some(false);
                } else {
                    open.capture.refuse(Refusal::SpotCallUnread);
                }
            }
            if call == Call::DepthStencil {
                open.capture.raster = open.raster_sources.and_then(|(source, override_selected)|
                    Some(RasterStores { source, override_selected, bytes: memory.read(encoder, 0x1d8)? }));
            }
            open.call(site, call, [regs[7], regs[6], regs[2], regs[1], regs[8]], bias);
        }
    }
}

/// Every seal condition a closed pass fails, not only the first (armed window only; count only: the pass is refused by its
/// first name as before): each of the capture's refusals (`seal_` and its name), and the cursors (an unread cursor, or a bind
/// after the close). The conditions are all checked while the pass is open (a refusal never stops the others), so the list is
/// whole when the close arrives.
fn count_layers(pass: &OpenPass, close: Option<u64>) {
    use super::whole::{name, spot_counting, spot_layers};
    let id = pass.capture.identity;
    if !spot_counting(id.epoch) { return; }
    let mut failed: Vec<&'static str> = pass.capture.refusals.iter().map(|why| why.seal_name()).collect();
    match (pass.bind_cursor, close) {
        (Some(bind), Some(close)) if bind > close => failed.push(name::BIND_AFTER_CLOSE),
        (Some(_), Some(_)) => {}
        _ => failed.push(name::CURSOR_UNREAD),
    }
    spot_layers(id.epoch, &failed);
}

/// A closed pass that got no window (so the CP will never try it) is counted by name in the whole-pass row (armed window
/// only): the capture's first refusal (`seal_` and its name), else an unread cursor or a bind after the close. A pass the
/// submit cut marked was counted as `spot_pass_unclosed` there.
fn count_no_window(pass: &OpenPass, close: Option<u64>) {
    use super::whole::{name, spot_counting, spot_drop};
    let id = pass.capture.identity;
    if !spot_counting(id.epoch) { return; }
    let refusals = &pass.capture.refusals;
    if refusals.contains(&Refusal::SpotPassUnclosed) { return; }
    let why = match (refusals.first(), pass.bind_cursor, close) {
        (Some(why), ..) => why.seal_name(),
        (None, Some(bind), Some(close)) if bind > close => name::BIND_AFTER_CLOSE,
        _ => name::CURSOR_UNREAD,
    };
    spot_drop(id.epoch, id.producer, id.bind_serial, why);
}

/// The producer of the Spot pass open on this thread, or None. Lock-free: a draw outside any Spot pass costs the
/// gate test, the epoch test and one seqlock read. An unproved read (`Err`) still goes on to the shard.
fn open_producer(epoch: u64) -> Option<(u64, &'static Store)> {
    let store: &'static Store = STORE.get()?;
    if !enabled(epoch) { return None; }
    let producer = super::super::span::producer()?;
    let view = if store.armed.load(Relaxed) == epoch { store.view.load(Relaxed) } else { 0 };
    match open_pass_in(store, epoch, producer, view) {
        Ok(None) => None,
        Ok(Some(_)) | Err(_) => Some((producer, store)),
    }
}

/// The DrawIndexOffset guard entered from 0x91440c (draw_sites.rs, return 0x914411): one receipt for the draw, when a
/// Spot pass is open on this thread. `regs` is the trampoline's register bank at the guard entry.
pub(in crate::gpu::native_pass) fn draw(epoch: u64, regs: &[u64; 16]) {
    let Some((producer, store)) = open_producer(epoch) else { return };
    let memory = Memory::current();
    let image = crate::jobidle::image_base();
    with_shard_in(store, epoch, producer, false, |shard| draw_in(shard, producer, regs, &memory, image));
}

/// The indirect multi draw call (0xa2a20a, guard 0x1d0b0d0) while a Spot pass is open: a form the lowering does not own.
pub(in crate::gpu::native_pass) fn indirect_multi(epoch: u64) {
    let Some((producer, store)) = open_producer(epoch) else { return };
    with_shard_in(store, epoch, producer, false, |shard| indirect_multi_in(shard, producer));
}

fn indirect_multi_in(shard: &mut Shard, producer: u64) {
    if let Some(open) = shard.open.get_mut(&producer) {
        open.capture.clear.draw_log.forms.add(Form::IndirectMulti);
        // This guard entry ends without a row receipt: no record is left for the next draw to take.
        stream_discard(producer);
    }
}

/// 7B's row stream calls, armed Spot path only. Under test each call is also logged (for the tests that check which
/// calls the guard made), then runs for real.
fn stream_take(producer: u64, encoder: u64, owner: u64, slot: u64, row: u64, part: u64) -> Result<StreamTable, TableRefusal> {
    #[cfg(test)]
    STREAM_CALLS.with(|calls| calls.borrow_mut().push(StreamCall::Take([producer, encoder, owner, slot, row, part])));
    take_row_stream(producer, encoder, owner, slot, row, part)
}

fn stream_discard(producer: u64) {
    #[cfg(test)]
    STREAM_CALLS.with(|calls| calls.borrow_mut().push(StreamCall::Discard(producer)));
    discard_row_stream(producer);
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
enum StreamCall { Take([u64; 6]), Discard(u64) }

#[cfg(test)]
thread_local! {
    static STREAM_CALLS: std::cell::RefCell<Vec<StreamCall>> = const { std::cell::RefCell::new(Vec::new()) };
}

enum Seen {
    Form(Form),
    /// A slot draw (the chain down to the Spot function held) whose reads failed or disagreed.
    Unread(Option<Form>),
    /// The packet needs the command buffer to grow.
    Grew,
    /// The receipt and the owner C the guard read (R-0x28).
    Draw(DrawReceipt, u64),
}

fn draw_in(shard: &mut Shard, producer: u64, regs: &[u64; 16], memory: &Memory<'_>, image: u64) {
    let Some(open) = shard.open.get_mut(&producer) else { return };
    let identity = open.capture.identity;
    if identity.mapping != memory.mapping { open.capture.refuse(Refusal::SpotIdentityUnread); }
    match read_draw(memory, image, regs, &identity) {
        Seen::Form(form) => open.capture.clear.draw_log.forms.add(form),
        Seen::Unread(form) => {
            if let Some(form) = form { open.capture.clear.draw_log.forms.add(form); }
            open.capture.refuse(Refusal::SpotDrawUnread);
            stream_discard(producer);
        }
        Seen::Grew => {
            open.capture.refuse(Refusal::SpotDrawUnread);
            stream_discard(producer);
        }
        Seen::Draw(mut receipt, owner) => {
            // The root call's table, taken once for this draw (every outcome consumes the record); a refusal
            // keeps its own name for the consumer.
            receipt.stream = Some(stream_take(producer, identity.encoder, owner, u64::from(receipt.slot), receipt.row, receipt.part));
            let log = &mut open.capture.clear.draw_log;
            if receipt.slot == 0 { log.forms.add(Form::Slot0); }
            if log.draws.len() == MAX_SPOT_DRAWS {
                if !open.capture.refusals.contains(&Refusal::SpotCaptureCapacity) { shard.counters.capacity_refused += 1; }
                open.capture.refuse(Refusal::SpotCaptureCapacity);
            } else {
                receipt.serial = RECEIPT_SERIAL.fetch_add(1, Relaxed) + 1;
                log.draws.push(receipt);
                shard.counters.max_draws = shard.counters.max_draws.max(log.draws.len() as u64);
            }
        }
    }
}

/// The reads at the guard entry. Frames, as the title's own pushes lay them out: R is the frame of 0x914360 (the
/// guard's caller, RBP at the entry), F the consumer 0xab57d0's frame (`u64[R]`). The consumer keeps its row in r15,
/// its part in r13 and its context in rbx, and 0xaba900 and 0xac3580 leave them alone, so they sit at R-8, R-0x18
/// and R-0x28. Nothing here writes guest memory.
fn read_draw(memory: &Memory<'_>, image: u64, regs: &[u64; 16], identity: &Identity) -> Seen {
    // A null base is no pointer: nothing is read at its offsets.
    let q = |base: u64, offset: i64| base.checked_add_signed(offset).filter(|_| base != 0)
        .and_then(|at| memory.u64(at, 0));
    let d = |base: u64, offset: i64| base.checked_add_signed(offset).filter(|_| base != 0)
        .and_then(|at| memory.read::<4>(at, 0)).map(u32::from_le_bytes);
    let rva = |value: Option<u64>| value.and_then(|value| value.checked_sub(image));
    let r = regs[5];
    // The frame must be the issue chain's: the consumer's call of 0xaba900.
    if rva(q(r, 8)) != Some(ROW_RETURN) { return Seen::Form(Form::Unclassified); }
    let Some(f) = q(r, 0) else { return Seen::Form(Form::Unclassified) };
    let consumer_return = rva(q(f, 8));
    let slot = match SLOT_RETURNS.iter().find(|(ret, _)| Some(*ret) == consumer_return) {
        Some(&(_, slot)) => slot,
        None => return Seen::Form(match consumer_return {
            Some(OPTIONAL_DRAWER_RETURN) => Form::OptionalDrawer,
            Some(FADE_RETURN) => Form::FadeWalk,
            _ => Form::Unclassified,
        }),
    };
    let unread = Seen::Unread((slot == 0).then_some(Form::Slot0));
    let Some(receipt) = (|| {
        // The consumer's own copy of the slot (0xab57fc), its context twice, and the encoder and buffer under it.
        if q(f, -0x730)? != u64::from(slot) { return None; }
        let c = q(r, -0x28)?;
        if q(f, -0x718)? != c { return None; }
        let e = q(c, 0)?;
        let cb = q(e, 0)?;
        if e != identity.encoder || cb != identity.cb || cb != regs[7] { return None; }
        // The row and its part (0xab5898, 0xab58a9), and the draw record the range comes from.
        let row = q(r, -8)?;
        let part = q(r, -0x18)?;
        if q(row, 8)? != part { return None; }
        let record = q(part, 0x20)?;
        let draw_range = [d(record, 0x38)?, d(record, 0x3c)?];
        let (technique, row_flags, encoder_flags, primitive) = (d(c, 0x138)?, d(row, 0x18)?, d(e, 8)?, d(e, 0x1a4)?);
        // The packet: the up cursor at the entry. The guard's own modifier test says whether it writes one.
        let up = q(cb, 0x10)?;
        let emitted = regs[1] as u32 & 0xe000_0000 != 0;
        if emitted {
            // `alloc_dw`: the room is the distance to the down cursor, less the reserved dwords. Less than the five
            // the packet needs and the grow callback runs: it can move the cursor and the storage. A down cursor
            // below the up cursor is no state to judge.
            let down = q(cb, 0x18)?;
            let room = down.checked_sub(up)? >> 2;
            if up == 0 || up & 3 != 0 || room.saturating_sub(u64::from(d(cb, 0x30)?)) < DRAW_DWORDS {
                return Some(None);
            }
        }
        let (pair, header_at) = guard_pair(memory, e, cb).unzip();
        Some(Some((DrawReceipt {
            serial: 0, slot, packet: up, emitted, row, part, technique, row_flags, encoder_flags, primitive,
            draw_range, root: None, index: None, stream: None, pair, header_at,
        }, c)))
    })() else { return unread };
    match receipt {
        Some((receipt, c)) => Seen::Draw(receipt, c),
        None => Seen::Grew,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const PRODUCER: u64 = 9;
    const ENCODER: u64 = 0x100;
    const CB: u64 = 0x400;
    const DATA_CB: u64 = 0x800;
    const FRAME: u64 = 0x900;
    const CONTEXT: u64 = 0xa00;
    const BLOCK: u64 = 0x1100;
    const RECORD: u64 = 0x7800;
    const ARENA: u64 = 0x9000;
    const OWNER: u64 = 0x5000;

    struct Fixture {
        shard: Shard,
        bytes: RefCell<Vec<u8>>,
        pair_offset: u32,
    }

    impl Fixture {
        fn new() -> Self {
            let fixture = Self {
                shard: Shard { epoch: 7, ..Shard::default() },
                bytes: RefCell::new(vec![0; 0x10000]),
                pair_offset: 4,
            };
            for (at, value) in [
                (ENCODER, CB), (CONTEXT, ENCODER),
                (CB, 0x1000), (CB + 8, 0x7000), (CB + 16, 0x2100), (CB + 24, 0x7000),
                (CB + 0x200, DATA_CB), (CB + 0x218, BLOCK), (CB + 0x220, ARENA),
                (DATA_CB, ARENA), (DATA_CB + 8, 0xa000), (DATA_CB + 24, ARENA),
            ] {
                fixture.put(at, &value.to_le_bytes());
            }
            fixture
        }

        fn put(&self, at: u64, bytes: &[u8]) {
            self.bytes.borrow_mut()[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        }

        fn put32(&self, at: u64, word: u32) { self.put(at, &word.to_le_bytes()); }

        fn start(&mut self, caller: u32, depth: u64) {
            if caller != SPOT { return; }
            let identity = Identity { epoch: 7, producer: PRODUCER, encoder: ENCODER, cb: CB, mapping: 0,
                generation: Some(Generation::Ordered(23)), bind_serial: 1 };
            let mut open = OpenPass::new(identity);
            let mut set = [0; 80];
            set[0x40..0x48].copy_from_slice(&depth.to_le_bytes());
            open.capture.set = Some(set);
            open.capture.bind = PassSlot { serial: 1, encoder: ENCODER, bind_rva: caller, depth, valid: 1, ..PassSlot::default() };
            if depth != 0 {
                let mut registers = [0; 0x88];
                for (dst, tag) in registers.chunks_exact_mut(8).zip(DEPTH_TAGS) {
                    dst[..4].copy_from_slice(&tag.to_le_bytes());
                    dst[4..].copy_from_slice(&(tag + 300).to_le_bytes());
                }
                open.capture.stencil_address = Some(0);
                open.capture.targets = Some(Arc::new(BindTargets { bases: [1, 0, 2], dims: [4, 4, 1],
                    info: [0x10, 316, 0x11, 317], registers: Some(registers) }));
            }
            self.shard.open.insert(PRODUCER, open);
        }

        fn fire(&mut self, site: u64, values: &[(usize, u64)], clear: Option<ClearRequest>) {
            let mut regs = [0; 16];
            regs[5] = FRAME;
            for &(i, value) in values { regs[i] = value; }
            let bytes = &self.bytes;
            let reader = |address: u64, out: &mut [u8]| {
                let start = usize::try_from(address).ok()?;
                out.copy_from_slice(bytes.borrow().get(start..start.checked_add(out.len())?)?);
                Some(())
            };
            observe(&mut self.shard, PRODUCER, site, &regs, Some(FRAME + 0x20), clear,
                matches!(site, 0xa12f27 | 0xa12f55 | 0xa12f83).then_some([4, 5]),
                &Memory::fixture(&reader), 0, |id| id.generation == Some(Generation::Ordered(23)));
        }

        fn ret(&self, rva: u64) { self.put(FRAME + 8, &rva.to_le_bytes()); }

        fn append(&mut self, caller: u64, slot: usize, pairs: &[[u32; 2]]) {
            let count = pairs.len() as u32;
            let first = self.pair_offset;
            self.pair_offset += count;
            self.put32(CB + 0x23c, 300 - self.pair_offset);
            self.put32(CB + 0x24c, 300);
            self.put32(BLOCK, 0xc002_9f00);
            self.put(BLOCK + 4, &(ARENA + 32).to_le_bytes());
            self.put32(BLOCK + 12, self.pair_offset - 4);
            for (i, [tag, value]) in pairs.iter().copied().enumerate() {
                let pos = ARENA + 8 * (first as u64 + i as u64);
                self.put32(pos, tag);
                self.put32(pos + 4, value);
            }
            self.ret(caller);
            self.fire(0x1d18444, &[(3, CB + 0x1f8), (13, slot as u64), (14, u64::from(count)), (15, 0x7300)], None);
        }

        fn viewport(&mut self, emit: bool) {
            if emit {
                self.ret(0x912486);
                self.fire(0x911f07, &[(3, ENCODER)], None);
                let vp = std::array::from_fn::<_, 16, _>(|i| [0x10f + i as u32, i as u32]);
                self.append(0x911f3c, 0, &vp);
            }
            self.ret(0x912486);
            self.fire(0x911f72, &[(3, ENCODER)], None);
        }

        fn colours(&mut self, emit: bool) {
            for (i, ret) in [0x912497, 0x9124ab, 0x9124bf, 0x9124d3, 0x9124e7, 0x9124fb, 0x91250f, 0x91251f]
                .into_iter().enumerate()
            {
                if emit {
                    self.fire(0x91281a, &[(3, ENCODER), (13, i as u64)], None);
                    self.append(0x912827, i, &[[0x318, i as u32]; 16]);
                }
                self.ret(ret);
                self.fire(0x912839, &[(3, ENCODER), (13, i as u64)], None);
            }
        }

        fn depth(&mut self, owner: Option<bool>) {
            let pairs = DEPTH_TAGS.map(|tag| [tag, tag + 300]);
            match owner {
                Some(true) => {
                    self.fire(0x912558, &[(14, ENCODER)], None);
                    self.append(0x9125a3, 0, &pairs);
                    self.append(0x912655, 0, &[[0x2fe, 1]]);
                }
                Some(false) => {
                    self.fire(0x912604, &[(14, ENCODER)], None);
                    self.append(0x912655, 0, &pairs);
                }
                None => {}
            }
            self.fire(0x912668, &[(14, ENCODER)], None);
        }

        fn clear(&mut self, draws: &[u64], status: u64, depth: u64) {
            self.put(FRAME + 0x20, &0xa12ef9u64.to_le_bytes());
            self.fire(0x9133f0, &[(7, ENCODER), (6, 2)], Some(ClearRequest {
                encoder: ENCODER, flags: 2, depth_bits: 1.0f32.to_bits(), stencil: 0,
            }));
            let selected = if depth == 0 { 0 } else { depth + 0x1dc };
            self.fire(0x91342e, &[(0, selected), (3, ENCODER)], None);
            if depth != 0 {
                self.put(FRAME + 0x20, &[0; 16]);
                self.put32(FRAME + 0x28, 15);
                self.put32(RECORD + 0x5c, 2 | 3 << 13);
                self.fire(0x91350f, &[(7, CB), (6, RECORD), (2, 1), (9, 0x1fff)], None);
                self.fire(0x1d25449, &[(14, 2), (7, 3), (13, RECORD)], None);
                for &position in draws {
                    if position != 0 {
                        for (i, word) in [0xc003_1502, 2, 3, 4, 0x41].into_iter().enumerate() {
                            self.put32(position + 4 * i as u64, word);
                        }
                    }
                    self.fire(0x1d21329, &[(7, CB), (6, 2), (2, 3), (1, 4), (8, 1)], None);
                    self.fire(0x1d2132e, &[(0, position)], None);
                }
                self.fire(0x91351c, &[(0, status)], None);
            }
            self.fire(0x913a8a, &[(3, ENCODER)], None);
            self.fire(0xa12ef9, &[], None);
        }

        fn finish(&mut self, optional: bool, close: bool) {
            for (site, call) in CALLS.into_iter().skip(1) {
                if call == Call::OptionalDrawer && !optional { continue; }
                if call == Call::DepthStencil {
                    self.fire(0xa12fd4, &[(0, ENCODER), (1, 0xb00), (7, 0xb00), (8, 0xb00)], None);
                    self.put(ENCODER + 0x1d8, &[123; 48]);
                }
                self.fire(site, &[(2, u64::from(call == Call::OptionalDrawer))], None);
            }
            if close { self.fire(CLOSE, &[(3, CONTEXT)], None); }
        }

        fn capture(&self) -> &SpotPassCapture { self.shard.closed.back().unwrap() }
    }

    #[test]
    fn spot_full_pass_records_order_and_positions() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        f.viewport(true);
        f.colours(true);
        f.depth(Some(true));
        f.clear(&[0x1700, 0x1720], 0, OWNER);
        f.finish(true, true);
        let capture = f.capture();
        assert_eq!(capture.refusals, []);
        assert_eq!(capture.fade_return, Some(CLOSE));
        assert_eq!(capture.calls.iter().map(|e| e.call).collect::<Vec<_>>(), CALLS.map(|(_, call)| call));
        assert!(capture.calls.iter().all(|event| event.identity == capture.identity));
        assert_eq!(capture.raster.as_ref().unwrap().bytes, [123; 48]);
        assert_eq!(capture.optional_drawer_taken, Some(true));
        assert!(matches!(&capture.depth, Some(DepthBranch::Owner { depth: Some(d), companion: Some(c) })
            if d.first_pair == 144 && d.position == ARENA + 8 * 148 && c.first_pair == 161));
        let clear = &capture.clear;
        assert_eq!(clear.outcome, Some(ClearOutcome::Fills));
        assert_eq!(clear.clamped, Some(ClearBounds { slices: [2, 3], mips: [0, 0] }));
        assert_eq!(clear.copied.as_ref().unwrap().encoded_depth, 0);
        assert_eq!(clear.fills.iter().map(|f| f.returned_position.unwrap()).collect::<Vec<_>>(), [0x1700, 0x1720]);
    }

    #[test]
    fn spot_cache_hit_keeps_checked_viewport_candidate_and_requires_history() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        let vp = std::array::from_fn::<_, 38, _>(|i| [0x10f + i as u32, 0.5f32.to_bits()]);
        f.append(0x1d226d6, 0, &vp);
        f.viewport(false);
        f.colours(false);
        f.depth(None);
        f.clear(&[], 0, OWNER);
        f.finish(false, true);
        assert!(matches!(f.capture().depth, Some(DepthBranch::Skipped)));
        assert!(matches!(&f.capture().viewport, Some(ViewportBranch::Skipped { predecessor_candidate: Some(v) })
            if v.words[4..] == [0.5f32.to_bits(); 2]));
        assert!(f.capture().colours.iter().all(|c| matches!(c, Some(ColourBranch::Skipped { selected: 0 }))));
        assert_eq!(f.capture().refusals, [Refusal::EffectiveAttachmentsUnread]);
    }

    #[test]
    fn spot_null_template_uses_the_shared_return_with_seventeen_pairs() {
        let mut f = Fixture::new();
        f.start(SPOT, 0);
        f.viewport(true);
        f.colours(true);
        f.depth(Some(false));
        f.clear(&[], 0, 0);
        f.finish(false, true);
        assert!(matches!(&f.capture().depth, Some(DepthBranch::NullTemplate { depth: Some(d) })
            if d.caller == 0x912655 && d.pairs.len() == 17));
        assert_eq!(f.capture().refusals, []);
    }

    #[test]
    fn spot_clear_noop_requires_a_completed_helper_or_guard() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        f.clear(&[], 0, OWNER);
        assert_eq!(f.shard.open[&PRODUCER].capture.clear.outcome, Some(ClearOutcome::NoOp));
        f.start(SPOT, 0);
        f.clear(&[], 0, 0);
        let c = &f.shard.open[&PRODUCER].capture.clear;
        assert_eq!(c.outcome, Some(ClearOutcome::NoOp));
        assert_eq!(c.selected_record, Some(0));
        assert!(c.copied.is_none());
    }

    #[test]
    fn spot_partial_clear_preserves_the_emission_before_failure() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        f.clear(&[0x1700, 0], 0x8a6c_001b, OWNER);
        let c = &f.shard.open[&PRODUCER].capture;
        assert_eq!(c.clear.outcome, Some(ClearOutcome::Partial));
        assert!(matches!(c.clear.fills[0].result, FillResult::Emitted { position: 0x1700, .. }));
        assert_eq!(c.clear.fills[1].result, FillResult::AllocationFailed);
        assert_eq!(c.refusals, [Refusal::ClearIntentUnread]);
    }

    #[test]
    fn spot_unclosed_pass_cannot_publish_a_completed_capture() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        f.clear(&[0x1700], 0, OWNER);
        f.finish(false, false);
        assert!(f.shard.closed.is_empty());
        let pass = f.shard.open.remove(&PRODUCER).unwrap();
        f.shard.publish(pass, false);
        assert_eq!(f.capture().fade_return, None);
        assert!(f.capture().refusals.contains(&Refusal::SpotPassUnclosed));
    }

    #[test]
    fn spot_disabled_light_has_no_bind_entry_and_no_capture() {
        let mut f = Fixture::new();
        f.fire(0xa12e48, &[], None);
        f.fire(0xa130d4, &[], None);
        assert!(f.shard.open.is_empty());
        assert!(f.shard.closed.is_empty());
    }

    #[test]
    fn spot_close_without_open_is_skipped_in_flight_and_publishes_nothing() {
        let mut f = Fixture::new();
        f.fire(CLOSE, &[(3, CONTEXT)], None);
        let c = f.shard.counters;
        assert_eq!((c.skipped_in_flight, c.orphan_closes, c.closes, c.opens_seen), (1, 0, 1, 0));
        assert!(f.shard.open.is_empty());
        assert!(f.shard.closed.is_empty());
        // Other sites with no open pass are still ignored without counting.
        f.fire(0xa12ef4, &[], None);
        assert_eq!(f.shard.counters, c);
        // A later full pass still captures normally and its own close is matched, not skipped.
        f.start(SPOT, OWNER);
        f.shard.counters.opens_seen += 1; // `start` bypasses `begin`
        f.viewport(true);
        f.colours(true);
        f.depth(Some(true));
        f.clear(&[0x1700, 0x1720], 0, OWNER);
        f.finish(true, true);
        let c = f.shard.counters;
        assert_eq!((c.skipped_in_flight, c.orphan_closes, c.closes, c.opens_seen), (1, 0, 2, 1));
        assert_eq!(f.shard.closed.len(), 1);
        assert_eq!(f.capture().refusals, []);
        assert_eq!(f.capture().fade_return, Some(CLOSE));
    }

    #[test]
    fn spot_second_close_without_open_is_an_orphan() {
        let mut f = Fixture::new();
        f.fire(CLOSE, &[(3, CONTEXT)], None);
        f.fire(CLOSE, &[(3, CONTEXT)], None);
        let c = f.shard.counters;
        assert_eq!((c.skipped_in_flight, c.orphan_closes, c.closes), (1, 1, 2));
        // A producer that saw an open has no pre-arm pass left: its next unmatched close is an orphan.
        let mut f = Fixture::new();
        f.shard.settled.insert(PRODUCER);
        f.fire(CLOSE, &[(3, CONTEXT)], None);
        let c = f.shard.counters;
        assert_eq!((c.skipped_in_flight, c.orphan_closes, c.closes), (0, 1, 1));
        assert!(f.shard.closed.is_empty());
    }

    fn local_store(shard: Shard) -> Store {
        let store = Store::new();
        let at = PRODUCER as usize % SHARDS;
        let mut guard = store.shards[at].lock();
        *guard = shard;
        store.slots[at].sync(&mut guard);
        drop(guard);
        store
    }

    fn resync(store: &Store) {
        let at = PRODUCER as usize % SHARDS;
        let mut guard = store.shards[at].lock();
        store.slots[at].sync(&mut guard);
    }

    #[test]
    fn spot_arm_records_the_view_and_restarts_the_window() {
        let mut f = Fixture::new();
        f.fire(CLOSE, &[(3, CONTEXT)], None);
        f.start(SPOT, OWNER);
        let store = local_store(std::mem::take(&mut f.shard));
        store.shards[PRODUCER as usize % SHARDS].lock().epoch = 7;
        assert_eq!(counters_in(&store, 7).skipped_in_flight, 1);
        arm_in(&store, 7, 3);
        assert_eq!((store.armed.load(Relaxed), store.view.load(Relaxed)), (7, 3));
        assert_eq!(counters_in(&store, 7), Counters::default());
        // The seen open pass survives the arm; a close now matches it.
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 0), Ok(Some(1)));
        // A stale epoch reads nothing.
        assert_eq!(counters_in(&store, 8), Counters::default());
    }

    #[test]
    fn spot_open_pass_returns_the_bind_serial_for_producer_and_view_only() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        f.shard.open.get_mut(&PRODUCER).unwrap().capture.view = 5;
        // A second producer in the same shard keeps its own entry.
        let other = PRODUCER + SHARDS as u64;
        let mut open = OpenPass::new(Identity { producer: other, bind_serial: 77, ..f.shard.open[&PRODUCER].capture.identity });
        open.capture.view = 6;
        f.shard.open.insert(other, open);
        let store = local_store(std::mem::take(&mut f.shard));
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 5), Ok(Some(1)));
        assert_eq!(open_pass_in(&store, 7, other, 6), Ok(Some(77)));
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 6), Ok(None));
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 4), Ok(None));
        assert_eq!(open_pass_in(&store, 7, PRODUCER + 1, 5), Ok(None));
        assert_eq!(open_pass_in(&store, 8, PRODUCER, 5), Ok(None));
        // The serial is the key `spot_pass` looks up: it matches the open pass's identity.
        assert_eq!(store.shards[PRODUCER as usize % SHARDS].lock().open[&PRODUCER].capture.identity.bind_serial, 1);
        store.shards[PRODUCER as usize % SHARDS].lock().open.remove(&PRODUCER);
        resync(&store);
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 5), Ok(None));
        assert_eq!(open_pass_in(&store, 7, other, 6), Ok(Some(77)));
    }

    #[test]
    fn spot_open_pass_is_lock_free_and_never_torn() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        let template = f.shard.open[&PRODUCER].capture.identity;
        let store = local_store(std::mem::take(&mut f.shard));
        let at = PRODUCER as usize % SHARDS;
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for k in 0..20000u64 {
                    let mut guard = store.shards[at].lock();
                    guard.open.clear();
                    if k % 5 != 4 {
                        let v = k % 3 + 1;
                        let mut open = OpenPass::new(Identity { bind_serial: v, ..template });
                        open.capture.view = v;
                        guard.open.insert(PRODUCER, open);
                    }
                    store.slots[at].sync(&mut guard);
                }
                stop.store(true, Relaxed);
            });
            // The reader holds no lock; the writer holds the shard lock the whole time it works.
            while !stop.load(Relaxed) {
                for v in 1..=3 {
                    match open_pass_in(&store, 7, PRODUCER, v) {
                        Ok(Some(serial)) => assert_eq!(serial, v),
                        Ok(None) | Err(OpenPassUnproved::Torn) => {}
                        Err(other) => panic!("{other:?}"),
                    }
                }
            }
        });
        // 19999 % 5 == 4: the last write closed the pass.
        assert!((1..=3).all(|v| open_pass_in(&store, 7, PRODUCER, v) == Ok(None)));
    }

    #[test]
    fn spot_open_pass_reports_a_torn_read_apart_from_no_open_pass() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        let store = local_store(std::mem::take(&mut f.shard));
        let slots = &store.slots[PRODUCER as usize % SHARDS];
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 9), Ok(None));
        // A writer stuck mid-update (odd sequence) never lets a read finish.
        slots.seq.fetch_add(1, Relaxed);
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 9), Err(OpenPassUnproved::Torn));
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 0), Err(OpenPassUnproved::Torn));
        slots.seq.fetch_add(1, Relaxed);
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 0), Ok(Some(1)));
    }

    #[test]
    fn spot_open_pass_reports_an_overflowed_mirror_apart_from_no_open_pass() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        let template = f.shard.open[&PRODUCER].capture.identity;
        for k in 1..=OPEN as u64 {
            let producer = PRODUCER + k * SHARDS as u64;
            let mut open = OpenPass::new(Identity { producer, bind_serial: 100 + k, ..template });
            open.capture.view = 3;
            f.shard.open.insert(producer, open);
        }
        assert_eq!(f.shard.open.len(), OPEN + 1);
        let last = PRODUCER + OPEN as u64 * SHARDS as u64;
        let store = local_store(std::mem::take(&mut f.shard));
        // A pass the mirror holds is still found; one it cannot show is not proved absent.
        assert_eq!(open_pass_in(&store, 7, PRODUCER, 0), Ok(Some(1)));
        assert_eq!(open_pass_in(&store, 7, last, 3), Err(OpenPassUnproved::Overflow));
        let absent = PRODUCER + (OPEN as u64 + 1) * SHARDS as u64;
        assert_eq!(open_pass_in(&store, 7, absent, 3), Err(OpenPassUnproved::Overflow));
        // Another shard's mirror is complete.
        assert_eq!(open_pass_in(&store, 7, PRODUCER + 1, 3), Ok(None));
        // The flag clears once the open set fits again.
        store.shards[PRODUCER as usize % SHARDS].lock().open.remove(&last);
        resync(&store);
        assert_eq!(open_pass_in(&store, 7, absent, 3), Ok(None));
        assert_eq!(open_pass_in(&store, 7, PRODUCER + SHARDS as u64, 3), Ok(Some(101)));
    }

    #[test]
    fn spot_off_hook_does_no_capture() {
        let _packet = crate::mem::test_state::PACKET.lock();
        assert!(!enabled(0));
        arm(0, 1);
        assert_eq!(open_pass(PRODUCER, 1), Ok(None));
        assert_eq!(counters(0), Counters::default());
        assert_eq!(open_at_disarm(0), 0);
        hook(0, 0x1d18444, &[u64::MAX; 16], Some(u64::MAX), None, None);
        assert_eq!(spot_pass(0, PRODUCER, 1).unwrap_err(), Refusal::PacketConsumedUnchecked);
    }

    #[test]
    fn spot_open_over_a_still_open_pass_counts_a_reopen() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        let template = f.shard.open[&PRODUCER].capture.identity;
        // A first open on an empty shard is not a reopen.
        let mut fresh = Shard { epoch: 7, ..Shard::default() };
        open_in(&mut fresh, 7, PRODUCER, template, 0);
        assert_eq!((fresh.counters.opens_seen, fresh.counters.passes_reopened, fresh.counters.passes_lost), (1, 0, 0));
        // An open for the same producer while its pass is still open replaces it: the old pass is published unclosed.
        open_in(&mut f.shard, 7, PRODUCER, Identity { bind_serial: 2, ..template }, 0);
        let c = f.shard.counters;
        assert_eq!((c.opens_seen, c.passes_reopened, c.passes_lost), (1, 1, 0));
        assert_eq!(f.shard.open[&PRODUCER].capture.identity.bind_serial, 2);
        assert!(f.capture().refusals.contains(&Refusal::SpotPassUnclosed));
        // A different producer's open is not a reopen.
        open_in(&mut f.shard, 7, PRODUCER + SHARDS as u64, template, 0);
        assert_eq!((f.shard.counters.opens_seen, f.shard.counters.passes_reopened), (2, 1));
    }

    #[test]
    fn spot_open_dropped_on_a_full_shard_counts_a_lost_pass() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        let template = f.shard.open[&PRODUCER].capture.identity;
        for k in 1..OPEN as u64 {
            open_in(&mut f.shard, 7, PRODUCER + k * SHARDS as u64, template, 0);
        }
        assert_eq!(f.shard.open.len(), OPEN);
        let before = f.shard.counters;
        open_in(&mut f.shard, 7, PRODUCER + OPEN as u64 * SHARDS as u64, template, 0);
        assert_eq!(f.shard.open.len(), OPEN);
        let c = f.shard.counters;
        assert_eq!((c.passes_lost, c.opens_seen, c.passes_reopened), (1, before.opens_seen, 0));
    }

    #[test]
    fn spot_open_dropped_on_a_busy_shard_lock_counts_a_lost_pass() {
        let store = local_store(Shard { epoch: 7, ..Shard::default() });
        arm_in(&store, 7, 0);
        let mut ran = 0;
        {
            let _held = store.shards[PRODUCER as usize % SHARDS].lock();
            // Only a Spot open counts as a lost pass; any other hook just marks the epoch lost.
            with_shard_in(&store, 7, PRODUCER, false, |_| ran += 1);
            assert_eq!(store.dropped_opens.load(Relaxed), 0);
            with_shard_in(&store, 7, PRODUCER, true, |_| ran += 1);
        }
        assert_eq!(ran, 0);
        assert_eq!(store.lost.load(Relaxed), 7);
        assert_eq!(counters_in(&store, 7).passes_lost, 1);
        // The next arm restarts the count; another epoch reads nothing.
        assert_eq!(counters_in(&store, 8).passes_lost, 0);
        arm_in(&store, 7, 0);
        assert_eq!(counters_in(&store, 7), Counters::default());
        with_shard_in(&store, 7, PRODUCER, true, |_| ran += 1);
        assert_eq!(ran, 1);
    }

    // ---- The draw receipts (the DrawIndexOffset guard) ----

    /// R, the frame of 0x914360 (RBP at the guard entry); F, the consumer's frame; C, the consumer's context.
    const DR: u64 = 0x2000;
    const DF: u64 = 0x3000;
    const DC: u64 = 0x4000;
    const DROW: u64 = 0x5000;
    const DPART: u64 = 0x5100;
    const DREC: u64 = 0x5200;
    const UP: u64 = 0x2100;
    const MODIFIER: u32 = 0xe000_0000;
    const SLOT_1: u64 = 0xa13041;

    impl Fixture {
        /// The title's stack and structs for one slot row, as `read_draw` reads them.
        fn seed_draw(&self, consumer_return: u64, slot: u64) {
            let w = |at: u64, value: u64| self.put(at, &value.to_le_bytes());
            w(DR + 8, ROW_RETURN);
            w(DR, DF);
            w(DR - 8, DROW);
            w(DR - 0x18, DPART);
            w(DR - 0x28, DC);
            w(DF + 8, consumer_return);
            w(DF - 0x730, slot);
            w(DF - 0x718, DC);
            w(DC, ENCODER);
            self.put32(DC + 0x138, 0xc);
            w(DROW + 8, DPART);
            self.put32(DROW + 0x18, 0x8);
            w(DPART + 0x20, DREC);
            self.put32(DREC + 0x38, 6);
            self.put32(DREC + 0x3c, 36);
            self.put32(ENCODER + 8, 0x4);
            self.put32(ENCODER + 0x1a4, 4);
        }

        fn hit_regs(&mut self, regs: &[u64; 16]) {
            let bytes = &self.bytes;
            let reader = |address: u64, out: &mut [u8]| {
                let start = usize::try_from(address).ok()?;
                out.copy_from_slice(bytes.borrow().get(start..start.checked_add(out.len())?)?);
                Some(())
            };
            draw_in(&mut self.shard, PRODUCER, regs, &Memory::fixture(&reader), 0);
        }

        fn draw_regs(modifier: u32) -> [u64; 16] {
            let mut regs = [0; 16];
            (regs[1], regs[2], regs[5], regs[6], regs[7]) = (u64::from(modifier), 36, DR, 6, CB);
            regs
        }

        fn hit(&mut self, modifier: u32) { self.hit_regs(&Self::draw_regs(modifier)); }

        fn pass(&self) -> &SpotPassCapture { &self.shard.open[&PRODUCER].capture }
    }

    fn stream_calls() -> Vec<StreamCall> { STREAM_CALLS.with(|calls| calls.take()) }

    #[test]
    fn spot_draw_discards_the_row_stream_when_no_receipt_comes_and_takes_it_on_every_receipt() {
        // Unread: the consumer's slot word disagrees.
        let mut f = drawing(SLOT_1, 1);
        f.put(DF - 0x730, &3u64.to_le_bytes());
        stream_calls();
        f.hit(MODIFIER);
        assert_eq!(stream_calls(), [StreamCall::Discard(PRODUCER)]);
        // Grew: the packet does not fit the command buffer.
        let mut f = drawing(SLOT_1, 1);
        f.put(CB + 0x18, &(UP + 8).to_le_bytes());
        stream_calls();
        f.hit(MODIFIER);
        assert_eq!(f.pass().refusals, [Refusal::SpotDrawUnread]);
        assert_eq!(stream_calls(), [StreamCall::Discard(PRODUCER)]);
        // Not a slot form: no stream call at all.
        let mut f = drawing(FADE_RETURN, 0);
        stream_calls();
        f.hit(MODIFIER);
        assert_eq!(stream_calls(), []);
        // A draw takes once, also the draw that finds the log full (the record is consumed either way).
        let mut f = drawing(SLOT_1, 1);
        f.put(CB + 0x18, &0xf000u64.to_le_bytes());
        stream_calls();
        for i in 0..MAX_SPOT_DRAWS as u64 + 1 {
            f.put(CB + 0x10, &(UP + 20 * i).to_le_bytes());
            f.hit(MODIFIER);
        }
        let calls = stream_calls();
        assert_eq!(calls.len(), MAX_SPOT_DRAWS + 1);
        assert!(calls.iter().all(|call| matches!(call, StreamCall::Take(_))));
    }

    #[test]
    fn spot_indirect_multi_discards_the_row_stream_only_with_a_pass_open() {
        let mut f = drawing(SLOT_1, 1);
        stream_calls();
        indirect_multi_in(&mut f.shard, PRODUCER);
        assert_eq!(f.pass().forms().indirect_multi, 1);
        assert_eq!(stream_calls(), [StreamCall::Discard(PRODUCER)]);
        indirect_multi_in(&mut f.shard, PRODUCER + 1);
        assert_eq!(stream_calls(), []);
    }

    fn drawing(consumer_return: u64, slot: u64) -> Fixture {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        f.seed_draw(consumer_return, slot);
        f
    }

    #[test]
    fn spot_draw_return_constants_are_the_spot_calls_plus_five() {
        let ret = |call: Call| CALLS.iter().find(|(_, c)| *c == call).unwrap().0 + 5;
        assert_eq!(SLOT_RETURNS, [(ret(Call::Slot(0)), 0), (ret(Call::Slot(1)), 1), (ret(Call::Slot(3)), 3)]);
        assert_eq!(OPTIONAL_DRAWER_RETURN, ret(Call::OptionalDrawer));
        assert_eq!(FADE_RETURN, ret(Call::Fade));
        assert_eq!(FADE_RETURN, CLOSE);
        assert_eq!(Refusal::SpotDrawUnread.name(), "spot_draw_unread");
    }

    #[test]
    fn spot_draw_receipt_reads_every_field() {
        let mut f = drawing(SLOT_1, 1);
        f.hit(MODIFIER);
        let pass = f.pass();
        assert_eq!(pass.refusals, []);
        assert_eq!(pass.forms(), FormCounts::default());
        let [draw] = pass.draws() else { panic!("{:?}", pass.draws()) };
        assert_eq!((draw.slot, draw.packet, draw.emitted), (1, UP, true));
        assert_eq!((draw.row, draw.part), (DROW, DPART));
        assert_eq!((draw.technique, draw.row_flags, draw.encoder_flags, draw.primitive), (0xc, 8, 4, 4));
        assert_eq!(draw.draw_range, [6, 36]);
        // No proven read on this path: left for the consumer to mark Unreadable. The stream is taken at the draw: with
        // 7B's switch off the table's own refusal stands.
        assert_eq!((draw.root, draw.index, draw.pair), (None, None, None));
        assert_eq!(draw.stream, Some(Err(TableRefusal::StateUnread)));
        assert_eq!(draw.stream.unwrap().unwrap_err().name(), "slot_state_unread");
        assert_eq!(stream_calls(), [StreamCall::Take([PRODUCER, ENCODER, DC, 1, DROW, DPART])]);
        assert_ne!(draw.serial, 0);
        assert_eq!(pass.receipt_at(UP), Some(draw));
        // The address must equal the packet's, not lie inside its five dwords.
        assert_eq!((pass.receipt_at(UP + 4), pass.receipt_at(UP - 4), pass.receipt_at(0)), (None, None, None));
        assert_eq!(pass.mapping(), 0);
        assert_eq!(pass.wireframe_override(), None);
    }

    #[test]
    fn spot_draw_slots_zero_one_and_three_and_the_slot_word_check() {
        for (ret, slot) in SLOT_RETURNS {
            let mut f = drawing(ret, u64::from(slot));
            f.hit(MODIFIER);
            let pass = f.pass();
            assert_eq!(pass.draws().iter().map(|d| d.slot).collect::<Vec<_>>(), [slot]);
            assert_eq!(pass.forms().slot0, u32::from(slot == 0));
            assert_eq!(pass.refusals, []);
        }
        // The consumer's own copy of the slot (F-0x730) must agree with the return.
        for slot in [0, 3] {
            let mut f = drawing(SLOT_1, slot);
            f.hit(MODIFIER);
            assert_eq!(f.pass().draws().len(), 0);
            assert_eq!(f.pass().refusals, [Refusal::SpotDrawUnread]);
        }
    }

    #[test]
    fn spot_draw_without_a_written_packet_has_a_receipt_but_no_address() {
        let mut f = drawing(SLOT_1, 1);
        f.hit(0x1fff_ffff);
        f.hit(0);
        let pass = f.pass();
        assert_eq!(pass.refusals, []);
        assert_eq!(pass.draws().iter().map(|d| (d.emitted, d.packet)).collect::<Vec<_>>(), [(false, UP), (false, UP)]);
        assert_eq!(pass.receipt_at(UP), None);
        // The next draw writes at the cursor the dropped ones left: the join finds only that packet.
        let mut f = drawing(SLOT_1, 1);
        f.hit(0);
        f.hit(MODIFIER);
        let pass = f.pass();
        assert_eq!(pass.draws().len(), 2);
        assert_eq!(pass.receipt_at(UP).map(|d| d.serial), Some(pass.draws()[1].serial));
        // The guard tests the three top bits of the modifier, each alone.
        for bit in [0x2000_0000, 0x4000_0000, 0x8000_0000] {
            let mut f = drawing(SLOT_1, 1);
            f.hit(bit);
            assert!(f.pass().draws()[0].emitted, "{bit:#x}");
        }
    }

    #[test]
    fn spot_draw_that_needs_the_buffer_to_grow_is_refused_with_no_receipt() {
        // Room is the signed dword distance, less the reserved dwords; the packet is five.
        for (down, reserved, grows) in [(UP + 20, 0, false), (UP + 16, 0, true), (UP + 24, 1, false), (UP + 20, 1, true),
            // A down cursor below the up cursor is no state to judge.
            (UP - 8, 0, true)]
        {
            let mut f = drawing(SLOT_1, 1);
            f.put(CB + 0x18, &down.to_le_bytes());
            f.put32(CB + 0x30, reserved);
            f.hit(MODIFIER);
            let pass = f.pass();
            assert_eq!(pass.draws().len(), usize::from(!grows), "{down:#x} {reserved}");
            assert_eq!(pass.refusals, if grows { vec![Refusal::SpotDrawUnread] } else { vec![] });
        }
        // A draw that writes nothing never grows the buffer.
        let mut f = drawing(SLOT_1, 1);
        f.put(CB + 0x18, &UP.to_le_bytes());
        f.hit(0);
        assert_eq!((f.pass().draws().len(), f.pass().refusals.len()), (1, 0));
        // An unaligned or null cursor is no packet position.
        for up in [0, UP + 2] {
            let mut f = drawing(SLOT_1, 1);
            f.put(CB + 0x10, &up.to_le_bytes());
            f.hit(MODIFIER);
            assert_eq!(f.pass().draws().len(), 0, "{up:#x}");
            assert_eq!(f.pass().refusals, [Refusal::SpotDrawUnread], "{up:#x}");
        }
    }

    #[test]
    fn spot_draw_refuses_when_a_read_fails_or_a_cross_check_differs() {
        let bad = 0xffff_0000u64;
        let cases: [(&str, Box<dyn Fn(&Fixture)>); 10] = [
            ("context copy", Box::new(|f| f.put(DF - 0x718, &(DC + 8).to_le_bytes()))),
            ("context unread", Box::new(|f| f.put(DR - 0x28, &bad.to_le_bytes()))),
            ("encoder", Box::new(|f| f.put(DC, &(ENCODER + 8).to_le_bytes()))),
            ("buffer", Box::new(|f| f.put(ENCODER, &(CB + 8).to_le_bytes()))),
            ("part", Box::new(|f| f.put(DROW + 8, &(DPART + 8).to_le_bytes()))),
            ("row unread", Box::new(|f| f.put(DR - 8, &bad.to_le_bytes()))),
            ("record unread", Box::new(|f| f.put(DPART + 0x20, &bad.to_le_bytes()))),
            ("record null", Box::new(|f| f.put(DPART + 0x20, &0u64.to_le_bytes()))),
            ("frame link", Box::new(|f| f.put(DR, &bad.to_le_bytes()))),
            ("slot", Box::new(|f| f.put(DF - 0x730, &9u64.to_le_bytes()))),
        ];
        for (name, break_it) in cases {
            let mut f = drawing(SLOT_1, 1);
            break_it(&f);
            f.hit(MODIFIER);
            let pass = f.pass();
            // A broken frame link is no slot form at all.
            if name == "frame link" {
                assert_eq!((pass.draws().len(), pass.forms().unclassified), (0, 1), "{name}");
                assert_eq!(pass.refusals, [], "{name}");
            } else {
                assert_eq!(pass.draws().len(), 0, "{name}");
                assert_eq!(pass.refusals, [Refusal::SpotDrawUnread], "{name}");
            }
        }
        // The buffer register must be the encoder's buffer.
        let mut f = drawing(SLOT_1, 1);
        let mut regs = Fixture::draw_regs(MODIFIER);
        regs[7] = CB + 8;
        f.hit_regs(&regs);
        assert_eq!(f.pass().draws().len(), 0);
        assert_eq!(f.pass().refusals, [Refusal::SpotDrawUnread]);
        // A slot-0 draw that cannot be read is still a slot-0 draw.
        let mut f = drawing(0xa1302a, 0);
        f.put(DROW + 8, &0u64.to_le_bytes());
        f.hit(MODIFIER);
        assert_eq!((f.pass().draws().len(), f.pass().forms().slot0), (0, 1));
    }

    #[test]
    fn spot_draw_forms_are_counted_and_only_the_slot_forms_get_receipts() {
        let mut f = drawing(OPTIONAL_DRAWER_RETURN, 0);
        f.hit(MODIFIER);
        f.seed_draw(FADE_RETURN, 0);
        f.hit(MODIFIER);
        f.hit(MODIFIER);
        f.seed_draw(0xa130a1, 0);
        f.hit(MODIFIER);
        // A frame that is not the consumer's call of the row issue function.
        f.seed_draw(SLOT_1, 1);
        f.put(DR + 8, &0x914500u64.to_le_bytes());
        f.hit(MODIFIER);
        // An unreadable frame chain.
        f.put(DR + 8, &ROW_RETURN.to_le_bytes());
        f.put(DR, &0xffff_0000u64.to_le_bytes());
        f.hit(MODIFIER);
        let pass = f.pass();
        assert_eq!(pass.forms(), FormCounts { slot0: 0, fade_walks: 2, optional_drawers: 1, indirect_multi: 0, unclassified: 3 });
        assert_eq!(pass.draws().len(), 0);
        // None of them refuses the pass: a consumer reads the counts.
        assert_eq!(pass.refusals, []);
        // The indirect multi form is counted by its own call site.
        let mut counts = pass.forms();
        counts.add(Form::IndirectMulti);
        assert_eq!(counts.indirect_multi, 1);
        counts.slot0 = u32::MAX;
        counts.add(Form::Slot0);
        assert_eq!(counts.slot0, u32::MAX);
    }

    #[test]
    fn spot_draw_keeps_the_most_receipts_and_refuses_the_next() {
        let mut f = drawing(SLOT_1, 1);
        // The fixture's command buffer ends at 0x7000: widen it so 1025 packets of 20 bytes fit.
        f.put(CB + 0x18, &0xf000u64.to_le_bytes());
        for i in 0..MAX_SPOT_DRAWS as u64 {
            f.put(CB + 0x10, &(UP + 20 * i).to_le_bytes());
            f.hit(MODIFIER);
        }
        assert_eq!(f.pass().draws().len(), MAX_SPOT_DRAWS);
        assert_eq!(f.pass().refusals, []);
        let serials: Vec<u64> = f.pass().draws().iter().map(|d| d.serial).collect();
        assert!(serials.windows(2).all(|pair| pair[0] < pair[1]));
        f.put(CB + 0x10, &(UP + 20 * MAX_SPOT_DRAWS as u64).to_le_bytes());
        f.hit(MODIFIER);
        assert_eq!(f.pass().draws().len(), MAX_SPOT_DRAWS);
        assert_eq!(f.pass().refusals, [Refusal::SpotCaptureCapacity]);
        assert_eq!(f.pass().receipt_at(UP + 20 * (MAX_SPOT_DRAWS as u64 - 1)).map(|d| d.serial), serials.last().copied());
        assert_eq!(f.pass().receipt_at(UP + 20 * MAX_SPOT_DRAWS as u64), None);
        // The cap is 1024: the pass met 1025 draws, kept 1024, and counted one capacity refusal and the largest log.
        assert_eq!((MAX_SPOT_DRAWS, f.shard.counters.max_draws, f.shard.counters.capacity_refused), (1024, 1024, 1));
        // A second draw past the cap is the same pass's refusal: the count stays one.
        f.put(CB + 0x10, &(UP + 20 * (MAX_SPOT_DRAWS as u64 + 1)).to_le_bytes());
        f.hit(MODIFIER);
        assert_eq!((f.shard.counters.max_draws, f.shard.counters.capacity_refused), (1024, 1));
    }

    #[test]
    fn spot_draw_of_sixty_five_keeps_every_receipt_and_prints_the_largest_log() {
        let mut f = drawing(SLOT_1, 1);
        for i in 0..65u64 {
            f.put(CB + 0x10, &(UP + 20 * i).to_le_bytes());
            f.hit(MODIFIER);
        }
        assert_eq!(f.pass().draws().len(), 65);
        assert_eq!(f.pass().refusals, []);
        assert!(f.pass().draws().iter().enumerate().all(|(i, d)| f.pass().receipt_at(UP + 20 * i as u64).map(|r| r.serial) == Some(d.serial)));
        assert_eq!((f.shard.counters.max_draws, f.shard.counters.capacity_refused), (65, 0));
        // The sum over shards takes the largest log and adds the refusals.
        let mut other = Shard { epoch: 7, ..Shard::default() };
        other.counters.max_draws = 70;
        other.counters.capacity_refused = 2;
        let store = local_store(Shard { counters: f.shard.counters, ..Shard { epoch: 7, ..Shard::default() } });
        store.shards[(PRODUCER as usize + 1) % SHARDS].lock().epoch = 7;
        store.shards[(PRODUCER as usize + 1) % SHARDS].lock().counters = other.counters;
        let sum = counters_in(&store, 7);
        assert_eq!((sum.max_draws, sum.capacity_refused), (70, 2));
    }

    #[test]
    fn spot_draw_outside_a_pass_or_under_another_mapping() {
        // No open pass for the producer: nothing changes and nothing is read.
        let mut f = Fixture::new();
        f.seed_draw(SLOT_1, 1);
        f.hit(MODIFIER);
        assert!(f.shard.open.is_empty() && f.shard.closed.is_empty());
        // The pass was bound under another mapping generation: the pass is refused, as the other hooks refuse it.
        let mut f = drawing(SLOT_1, 1);
        f.shard.open.get_mut(&PRODUCER).unwrap().capture.identity.mapping = 5;
        f.hit(MODIFIER);
        assert_eq!(f.pass().refusals, [Refusal::SpotIdentityUnread]);
        // Off: the epoch gate and the lock-free open test come first, with no store read.
        assert!(open_producer(0).is_none());
    }

    #[test]
    fn spot_draw_refusal_keeps_the_pass_out_of_the_window_list_and_seals_it_with_its_name() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        f.shard.open.get_mut(&PRODUCER).unwrap().bind_cursor = Some(0x1000);
        f.seed_draw(SLOT_1, 1);
        f.put(CB + 0x18, &(UP + 16).to_le_bytes());
        f.hit(MODIFIER);
        f.viewport(true);
        f.colours(true);
        f.depth(Some(true));
        f.clear(&[0x1700, 0x1720], 0, OWNER);
        f.finish(true, true);
        assert_eq!(f.capture().refusals, [Refusal::SpotDrawUnread]);
        assert!(f.shard.windows.is_empty());
        // The same pass with a readable draw: a window, the draw's receipt and the wireframe flag after the seal.
        let mut g = Fixture::new();
        g.start(SPOT, OWNER);
        g.shard.open.get_mut(&PRODUCER).unwrap().bind_cursor = Some(0x1000);
        g.seed_draw(SLOT_1, 1);
        g.hit(MODIFIER);
        g.viewport(true);
        g.colours(true);
        g.depth(Some(true));
        g.clear(&[0x1700, 0x1720], 0, OWNER);
        g.finish(true, true);
        assert_eq!(g.capture().refusals, []);
        assert_eq!(g.shard.windows.len(), 1);
        assert_eq!(g.capture().draws().len(), 1);
        assert_eq!(g.capture().receipt_at(UP).map(|d| d.slot), Some(1));
        assert_eq!(g.capture().wireframe_override(), Some(true));
    }

    /// An epoch no other test uses: the whole-pass accounting of these tests counts only passes of this epoch, so the
    /// tests that run beside them (epoch 7) add nothing to it.
    const ACCOUNT_EPOCH: u64 = 4242;

    /// A pass opened under `ACCOUNT_EPOCH` with the bind cursor `bind` and the serial `serial`, then run to its close.
    fn run_to_close(f: &mut Fixture, serial: u64, bind: Option<u64>, generation: Option<Generation>) {
        f.pair_offset = 4;
        f.start(SPOT, OWNER);
        {
            let open = f.shard.open.get_mut(&PRODUCER).unwrap();
            open.bind_cursor = bind;
            open.capture.identity.epoch = ACCOUNT_EPOCH;
            open.capture.identity.bind_serial = serial;
            open.capture.identity.generation = generation;
        }
        f.viewport(true);
        f.colours(true);
        f.depth(Some(true));
        f.clear(&[0x1700, 0x1720], 0, OWNER);
        f.finish(true, true);
    }

    fn whole_tokens() -> Vec<(&'static str, u64)> { super::super::whole::totals().3 }

    #[test]
    fn a_closed_pass_with_no_window_counts_its_first_refusal_or_its_cursor_by_name() {
        let _g = super::super::whole::quiet();
        let mut f = Fixture::new();
        // Unarmed (the whole pass off, or its window not armed): no pass is counted, whatever its close found.
        run_to_close(&mut f, 1, Some(0x1000), None);
        assert_eq!(f.capture().refusals, [Refusal::SpotIdentityUnread]);
        assert!(f.shard.windows.is_empty());
        assert_eq!(whole_tokens(), []);
        // Armed: a capture with no generation that closes is counted as the seal's identity refusal, once.
        super::super::whole::spot_arm_for_test(ACCOUNT_EPOCH);
        run_to_close(&mut f, 2, Some(0x1000), None);
        assert_eq!(whole_tokens(), [("seal_spot_identity_unread", 1)]);
        assert!(f.shard.windows.is_empty());
        // A whole pass whose cursors were not both read, or whose bind lies after its close, has a name of its own.
        run_to_close(&mut f, 3, None, Some(Generation::Ordered(23)));
        run_to_close(&mut f, 4, Some(u64::MAX), Some(Generation::Ordered(23)));
        assert_eq!(f.capture().refusals, []);
        assert_eq!(whole_tokens(), [("seal_spot_identity_unread", 1), ("spot_bind_after_close", 1), ("spot_window_cursor_unread", 1)]);
        assert!(f.shard.windows.is_empty());
        // A pass the submit cut marked is counted by the submit cut, not again at its close.
        f.start(SPOT, OWNER);
        {
            let open = f.shard.open.get_mut(&PRODUCER).unwrap();
            open.capture.identity.epoch = ACCOUNT_EPOCH;
            open.capture.refuse(Refusal::SpotPassUnclosed);
        }
        f.fire(CLOSE, &[(3, CONTEXT)], None);
        assert_eq!(whole_tokens(), [("seal_spot_identity_unread", 1), ("spot_bind_after_close", 1), ("spot_window_cursor_unread", 1)]);
        // Every refusal has a seal token made of its own name.
        for why in [Refusal::TargetRecordUnread, Refusal::EffectiveAttachmentsUnread, Refusal::ClearIntentUnread, Refusal::ClearPending,
            Refusal::PacketConsumedUnchecked, Refusal::SpotPassUnclosed, Refusal::SpotCallUnread, Refusal::SpotIdentityUnread,
            Refusal::SpotCaptureCapacity, Refusal::SpotDrawUnread]
        {
            assert_eq!(why.seal_name(), format!("seal_{}", why.name()));
        }
    }

    /// The library's cb init as the hook sees it: [cb] the object, [begin] in slot 6, [end] in slot 2.
    fn cb_init(cb: u64) {
        let mut regs = [0u64; 16];
        (regs[0], regs[6], regs[2]) = (cb, 0x4000_0000, 0x4000_2000);
        crate::engine::handover_cb_init(regs.as_ptr(), 0);
    }

    #[test]
    fn the_construction_receipt_of_the_cbs_own_init_is_the_pass_identity_in_a_window_with_no_readers() {
        use crate::gpu::native_pass::{order, span};
        let _g = super::super::whole::quiet();
        order::install();
        order::stop();
        let memory = Memory::fixture(&|_, _| None);
        const EPOCH: u64 = 9101;
        const OLD: u64 = 0x5000_0100;
        const NEW: u64 = 0x5000_0200;
        let identity = |cb: u64| Identity { epoch: EPOCH, producer: 1, encoder: 0x10, cb, mapping: 0, bind_serial: 1,
            generation: generation(EPOCH, cb, &memory) };
        // Unarmed: the hook takes no receipt, nothing is counted, nothing of the book is touched.
        cb_init(OLD);
        assert_eq!((order::construction_epoch(), order::cbinit_cost()), (0, (0, 0)));
        assert!(identity(OLD).generation.is_none());
        // A cb initialised before the arm has no receipt of this epoch: it refuses until its own next init (strict).
        order::arm_constructions(EPOCH);
        assert!(identity(OLD).generation.is_none());
        assert_eq!(OpenPass::new(identity(OLD)).capture.refusals, [Refusal::SpotIdentityUnread]);
        // The readers and the walks stay off: the order epoch and the walk gate are as they were.
        assert_eq!((order::construction_epoch(), order::epoch()), (EPOCH, 0));
        assert_eq!(span::GATE.load(Acquire) & span::ORDER_WALKS, 0);
        // A cb initialised after the arm has the engine's receipt of that life: the identity the pass reads.
        cb_init(NEW);
        assert!(matches!(identity(NEW).generation, Some(Generation::Ordered(_))));
        assert_eq!(OpenPass::new(identity(NEW)).capture.refusals, []);
        assert_eq!(order::cbinit_cost().0, 1);
        // The next init of the cb starts a new life: the earlier pass's identity is no longer current.
        let first = identity(NEW);
        cb_init(NEW);
        assert!(!first.current() && identity(NEW).current());
        // A grow ends the life too (the cb's storage moved): the pass's identity is no longer current.
        let grown = identity(NEW);
        order::invalidate(NEW);
        assert!(!grown.current());
        cb_init(NEW);
        assert_eq!((order::epoch(), span::GATE.load(Acquire) & span::ORDER_WALKS), (0, 0));
        // Stop and end clear it (end only for its own epoch).
        order::end(EPOCH + 1);
        assert_eq!(order::construction_epoch(), EPOCH);
        order::end(EPOCH);
        assert_eq!(order::construction_epoch(), 0);
        order::arm_constructions(EPOCH);
        order::stop();
        assert_eq!(order::construction_epoch(), 0);
        let made = order::cbinit_cost();
        cb_init(NEW);
        assert_eq!(order::cbinit_cost(), made, "stopped: the hook takes no receipt");
    }

    #[test]
    fn a_closed_pass_adds_to_every_seal_condition_it_fails_and_to_an_only_bucket_only_if_it_fails_one() {
        let _g = super::super::whole::quiet();
        let mut f = Fixture::new();
        // Unarmed: nothing is counted.
        run_to_close(&mut f, 1, None, None);
        assert_eq!(super::super::whole::layers_for_test(), (0, vec![], vec![]));
        super::super::whole::spot_arm_for_test(ACCOUNT_EPOCH);
        // No generation and no cursor: two conditions, so both count and neither only_ bucket does.
        run_to_close(&mut f, 2, None, None);
        assert_eq!(super::super::whole::layers_for_test(),
            (1, vec![("seal_spot_identity_unread", 1), ("spot_window_cursor_unread", 1)], vec![]));
        // A generation and no cursor: the one condition counts, with its only_ bucket.
        run_to_close(&mut f, 3, None, Some(Generation::Ordered(23)));
        // A whole pass: counted as sealed, adds to no condition.
        run_to_close(&mut f, 4, Some(0x1000), Some(Generation::Ordered(23)));
        assert_eq!(super::super::whole::layers_for_test(),
            (3, vec![("seal_spot_identity_unread", 1), ("spot_window_cursor_unread", 2)], vec![("spot_window_cursor_unread", 1)]));
    }

    #[test]
    fn the_sixty_fifth_window_of_a_shard_counts_the_evicted_one_unless_a_lookup_found_it() {
        let _g = super::super::whole::quiet();
        super::super::whole::spot_arm_for_test(ACCOUNT_EPOCH);
        let mut f = Fixture::new();
        for serial in 1..=RETAINED as u64 {
            run_to_close(&mut f, serial, Some(0x1000), Some(Generation::Ordered(23)));
        }
        assert_eq!(f.shard.windows.len(), RETAINED);
        assert_eq!(whole_tokens(), []);
        run_to_close(&mut f, RETAINED as u64 + 1, Some(0x1000), Some(Generation::Ordered(23)));
        assert_eq!(f.shard.windows.len(), RETAINED);
        assert_eq!(whole_tokens(), [("spot_window_evicted", 1)]);
        // The next oldest window was found by a lookup: its eviction is not a pass nobody saw.
        let oldest = *f.shard.windows.front().unwrap();
        super::super::whole::spot_found_for_test(&[oldest]);
        run_to_close(&mut f, RETAINED as u64 + 2, Some(0x1000), Some(Generation::Ordered(23)));
        assert_eq!(whole_tokens(), [("spot_window_evicted", 1)]);
    }

    #[test]
    fn a_window_is_returned_once_and_a_window_outside_the_range_or_the_epoch_stays() {
        let _g = super::super::whole::quiet();
        let store = TestWindows::new(7);
        let w = |bind_serial: u64, bind: u64, epoch: u64| SealWindow { epoch, producer: 1, bind_serial, cb: 0x100, bind, close: bind + 0x40 };
        for window in [w(1, 0x1000, 7), w(2, 0x1100, 7), w(3, 0x3000, 7), w(4, 0x1200, 8)] { store.close(window); }
        let first = store.find(7, 0x1000, 0x2000);
        assert_eq!(first.iter().map(|x| x.bind_serial).collect::<Vec<_>>(), [1, 2]);
        // Looked up again over the same range: nothing (a reused cb ring never finds the old frame's windows).
        assert!(store.find(7, 0x1000, 0x2000).is_empty());
        // What was outside the range or of another epoch is still queued, and found by its own lookup, once.
        assert_eq!(store.queued(), 2);
        assert_eq!(store.find(7, 0x3000, 0x4000).len(), 1);
        assert!(store.find(7, 0x3000, 0x4000).is_empty());
        assert_eq!(store.queued(), 1);
        // The next frame's window at the same bind is the only one the next lookup returns.
        store.close(w(5, 0x1000, 7));
        assert_eq!(store.find(7, 0x1000, 0x2000).iter().map(|x| x.bind_serial).collect::<Vec<_>>(), [5]);
    }

    #[test]
    fn spot_open_at_disarm_counts_the_passes_still_open_in_the_epoch() {
        let mut f = Fixture::new();
        f.start(SPOT, OWNER);
        let template = f.shard.open[&PRODUCER].capture.identity;
        open_in(&mut f.shard, 7, PRODUCER + SHARDS as u64 + 1, template, 0);
        let store = local_store(std::mem::take(&mut f.shard));
        assert_eq!(open_at_disarm_in(&store, 7), 2);
        assert_eq!(open_at_disarm_in(&store, 8), 0);
        // Nothing open (a closed pass only) is zero.
        let mut g = Fixture::new();
        g.start(SPOT, OWNER);
        g.fire(CLOSE, &[(3, CONTEXT)], None);
        assert!(g.shard.open.is_empty());
        assert_eq!(open_at_disarm_in(&local_store(std::mem::take(&mut g.shard)), 7), 0);
    }
}
