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

/// A wait with its tag and the packet it sits at.
#[derive(Clone, Copy, Debug)]
pub struct PieceWait {
    pub at: u64,
    pub addr: u64,
    pub tag: WaitTag,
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

/// One copy-kernel result: its destination range and the stream position.
#[derive(Clone, Debug)]
pub struct Version {
    pub id: u64,
    /// The dispatch packet's address.
    pub pos: u64,
    /// The destination: address and bytes.
    pub dst: (u64, u64),
    pub words: Arc<Vec<u32>>,
    /// The guest ranges it read (control block, source).
    pub inputs: Vec<(u64, u64)>,
    /// Versions this one read through.
    pub through: Vec<u64>,
}

/// The versions a piece sees.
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
    pub waits: Vec<PieceWait>,
    pub kind: PieceKind,
    /// Commands (draws and dispatches) in it.
    pub cost: u32,
    pub walk_reads: Vec<WalkRead>,
    /// Seamless part id.
    pub part: u64,
    pub end: PieceEnd,
    /// It holds a packet that orders the GPU's work or state the planner does not track: only
    /// the committer records it, and pieces after it wait for it to be committed.
    pub barrier: bool,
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
