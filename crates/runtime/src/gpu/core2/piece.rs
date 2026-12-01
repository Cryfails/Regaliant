//! Piece types. The planner makes a `Piece`; it is immutable and shared.

use std::sync::Arc;

use super::super::cp::ChunkState;

/// Why a piece is not an ordinary recorded one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    Record,
    /// One command the committer records itself, learned from a give-back.
    Learned(super::sets::Reason),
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

/// A wait with its tag and the packet it sits at.
#[derive(Clone, Copy, Debug)]
pub struct PieceWait {
    pub at: u32,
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
    pub state: ChunkState,
    /// Names of the context stack depth and the fence flag the old chunk
    /// state does not carry.
    pub ctx_depth: u32,
    pub fence_pending: bool,
    pub unknown: Vec<UnknownReg>,
}

/// One copy-kernel result: its destination range and the stream position.
#[derive(Clone, Debug)]
pub struct Version {
    pub id: u64,
    pub pos: u32,
    pub dst: (u64, u64),
    pub words: Arc<Vec<u32>>,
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

/// A range of one buffer, cut by the planner.
pub struct Piece {
    /// Stream order.
    pub id: u64,
    pub sub: u64,
    pub buf: (u64, u64),
    pub from: u32,
    pub to: u32,
    pub depth: u32,
    pub start: PieceStart,
    /// The front end 2 epoch the piece needs.
    pub want: u64,
    pub frame: u64,
    pub tune_gen: u64,
    pub versions: VersionSet,
    pub waits: Vec<PieceWait>,
    pub kind: PieceKind,
    pub cost: u32,
    pub walk_reads: Vec<WalkRead>,
    /// Seamless part id.
    pub part: u64,
}
