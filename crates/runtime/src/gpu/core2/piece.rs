//! Piece types. The planner makes a `Piece`; it is immutable and shared.

use std::sync::Arc;

use super::super::cp::WalkState;
use super::sets::Reason;

/// Why a piece is not an ordinary recorded one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    Record,
    /// One command the committer records itself, learned from a give-back.
    Learned(Reason),
    /// The committer runs the rest of the submission itself; the planner starts again after it.
    Horizon,
    /// Held back until the committer passes this wait (W5).
    HeldBy(u32),
}

/// A wait inside a piece, tagged by the planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitTag {
    /// Own earlier write.
    W1,
    /// Met at plan time.
    W2,
    /// Promised by another queue.
    W3,
    /// Not met, a GPU queue writes it.
    W4,
    /// Not met, the CPU or unknown writes it.
    W5,
}

impl WaitTag {
    pub fn index(self) -> usize {
        match self {
            WaitTag::W1 => 0,
            WaitTag::W2 => 1,
            WaitTag::W3 => 2,
            WaitTag::W4 => 3,
            WaitTag::W5 => 4,
        }
    }
}

/// A wait with its tag and the packet it sits at, and the compare it makes (a hold lifts when
/// memory or a promise meets it, `cp::core2_wait_ready`).
#[derive(Clone, Copy, Debug)]
pub struct PieceWait {
    pub at: u64,
    pub addr: u64,
    pub tag: WaitTag,
    pub wide: bool,
    pub func: u32,
    pub mask: u64,
    pub reference: u64,
}

/// What blocks the claim scan in a barrier piece (`Piece::block_kind`). Waits can be lifted
/// (memory or a promise meets them, draft 1j); the others hold until the committer passes them.
pub const BK_NONE: u8 = 0;
pub const BK_W3: u8 = 1;
pub const BK_W4: u8 = 2;
pub const BK_W5: u8 = 3;
/// A wait on a register or on a label that cannot be read.
pub const BK_REG: u8 = 4;
pub const BK_FLIP: u8 = 5;
pub const BK_SAFE: u8 = 6;
pub const BK_LOD: u8 = 7;
/// Any other port private op.
pub const BK_OTHER: u8 = 8;
pub const BK_HORIZON: u8 = 9;
pub const BK_NAMES: [&str; 10] = ["none", "wait W3", "wait W4", "wait W5", "wait on a register or an unreadable label", "FLIP", "WAIT_SAFE_FOR_RENDERING", "LOD_STATS", "other private op", "horizon"];

/// Whether a block kind can be lifted by the label meeting its wait.
pub fn bk_liftable(k: u8) -> bool {
    matches!(k, BK_W3 | BK_W4 | BK_W5)
}

/// A register set from an indirect record: its record address and field.
#[derive(Clone, Copy, Debug)]
pub struct UnknownReg {
    pub reg: u32,
    pub record: u64,
    pub field: u32,
}

/// The state a piece starts from.
#[derive(Clone)]
pub struct PieceStart {
    /// Registers, context stack and the SH registers indirect draws set (`walk.unknown`).
    pub walk: WalkState,
    /// Not tracked by the planner in S2 (the committer keeps its own).
    pub fence_pending: bool,
    /// The record address of each unknown register (S3).
    pub unknown: Vec<UnknownReg>,
}

/// A word range a version read through an earlier version of the planner: that version, the range
/// [lo, hi) and the packet of the copy that read it.
#[derive(Clone, Copy, Debug)]
pub struct Through {
    pub vid: u64,
    pub lo: u64,
    pub hi: u64,
    pub pkt: u64,
}

/// One copy-kernel result: its destination range and the stream position.
#[derive(Clone)]
pub struct Version {
    pub id: u64,
    /// The piece it was made in (0 until the piece is cut).
    pub piece: u64,
    /// The dispatch packet's address.
    pub pos: u64,
    /// `exec::next_seq()` when the planner evaluated it (0: not kept, `tune core2_serve` 0). Every
    /// batch pushed from this sequence on is later than what the planner read.
    pub p0: u64,
    /// The sequence of the batch holding its dispatch, set by the committer when a pusher dates it (0:
    /// not dated, `u64::MAX`: refused). Shared by every clone of the version (`tune core2_vend`).
    pub seq: Arc<std::sync::atomic::AtomicU64>,
    /// The destination: address and bytes.
    pub dst: (u64, u64),
    pub words: Arc<Vec<u32>>,
    /// The destination's words at plan time (the staleness guard: memory holds them until the copy
    /// runs). Empty when not kept or not readable.
    pub old: Arc<[u32]>,
    /// The words of earlier versions over the same destination (oldest first, at most 8): memory
    /// may hold one of them until this copy runs.
    pub earlier: Vec<Arc<Vec<u32>>>,
    /// The guest ranges it read (control block, source).
    pub inputs: Vec<(u64, u64)>,
    /// The ranges it read through earlier versions of the planner.
    pub through: Vec<Through>,
    /// The program's address and code hash, and what it was computed from (kept to publish it).
    pub program: u64,
    pub hash: u64,
    pub from: Arc<super::super::forward::Inputs>,
}

/// The versions a piece made.
#[derive(Clone, Default)]
pub struct VersionSet {
    pub list: Vec<Arc<Version>>,
}

/// A word the planner read to derive state: address, value.
#[derive(Clone, Copy, Debug)]
pub struct WalkRead {
    pub addr: u64,
    pub value: u32,
}

/// What a piece ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceEnd {
    /// A range of packets (or a horizon).
    None,
    /// A marker: top-level command buffer `top_buf` ended.
    Buffer,
    /// A marker: the submission ended.
    Submission,
}

/// A range of packets of one command buffer, cut by the planner.
pub struct Piece {
    /// Stream order.
    pub id: u64,
    /// The planner's generation (a restart makes a new one).
    pub gn: u64,
    pub sub: u64,
    /// The command buffer the range is in: address and size in dwords.
    pub buf: (u64, u32),
    /// The top-level command buffer of the submission it is in.
    pub top_buf: usize,
    /// The packets are in [from, to).
    pub from: u64,
    pub to: u64,
    /// Indirect buffer nesting (0: top level).
    pub depth: u32,
    pub start: PieceStart,
    /// The front end 2 epoch the piece needs (section 8.3).
    pub want: u64,
    pub frame: u64,
    pub tune_gen: u64,
    pub versions: VersionSet,
    /// The live versions with words at the piece's start, by destination (S3b-2; empty with `tune
    /// core2_serve` 0). Shared between the pieces that start with the same live list.
    pub start_versions: Arc<[Arc<Version>]>,
    /// The compute queues' versions known when the piece was planned (S3b-4, `core2::cplan`): the
    /// plan's answers at the waits before it, less those a later copy overlaps. Empty with `tune
    /// core2_cplan` 0. The claim adds those a lifted hold's waits find (`Claim::foreign`).
    pub foreign: Arc<[Arc<super::cplan::CVersion>]>,
    /// The oldest `p0` among `start_versions` and `versions` (`u64::MAX`: none): the write history
    /// is kept back to it while the piece is queued.
    pub min_p0: u64,
    pub waits: Vec<PieceWait>,
    pub kind: PieceKind,
    /// Commands (draws and dispatches) in it.
    pub cost: u32,
    pub walk_reads: Vec<WalkRead>,
    /// Lane SCK2: how the walk reads are kept, as the planner read `tune core2_scheck` for the submission:
    /// 0 as `walk_reads` (the flat list), 1 as `walk_runs` and `walk_vals` only (`walk_reads` is empty), 2 both
    /// (the check mode).
    pub wrun: u8,
    /// Lane SCK2 (`wrun` 1 and 2): the words the walk read, in order, as runs of next-word addresses:
    /// (address, first index in `walk_vals`, words). Every read is kept, duplicates too.
    pub walk_runs: Vec<(u64, u32, u32)>,
    pub walk_vals: Vec<u32>,
    /// Seamless part id.
    pub part: u64,
    pub end: PieceEnd,
    /// It holds a packet that orders the GPU's work or state the planner does not track: only
    /// the committer records it, and pieces after it wait for it to be committed.
    pub barrier: bool,
    /// Lane PASS: `tune core2_pass` as the planner read it for the submission (0: as before). Recorder and
    /// committer obey this, not the tune.
    pub pass: u8,
    /// Lane PASS: committer-packet runs in it, and each run's packet addresses [at, next) and kind (0 wait,
    /// 1 memory write, 2 other). Empty at pass 0.
    pub cpk: u16,
    pub runs: Vec<(u64, u64, u8)>,
    /// It holds a packet that stops the claim scan until the committer passes it (draft 1i): a
    /// wait that is neither W2 nor W1 by value, FLIP, WAIT_SAFE_FOR_RENDERING, LOD_STATS, another
    /// port private op. Every other barrier piece is passed over (the committer records it).
    pub block: bool,
    /// What blocks (`BK_*`; the first hard cause, else the first wait's), and whether some cause
    /// is not a wait a label can lift.
    pub block_kind: u8,
    pub hard_block: bool,
    /// `tune core2_cpw` 3 and up (lane CPX2), counting only: the nearest blocking piece cut before it in
    /// its generation (`u64::MAX`: none), its `BK_*`, and the command pieces cut between that piece and
    /// this one (0: the first command piece behind it; saturating). `u64::MAX`, `BK_NONE`, 0 below 3.
    pub hold_id: u64,
    pub hold_kind: u8,
    pub hold_pos: u16,
    /// A hash of its command dwords as the planner read them.
    pub hash: u64,
    /// Indirect buffer packets before it: (address, dwords, hash).
    pub chk: Vec<(u64, u32, u64)>,
    /// What is left to run from its start, innermost first: (address, dwords, depth). A horizon
    /// runs these, then the submission's later top-level buffers.
    pub rest: Vec<(u64, u32, u32)>,
    /// The same from its end.
    pub rest_to: Vec<(u64, u32, u32)>,
}
