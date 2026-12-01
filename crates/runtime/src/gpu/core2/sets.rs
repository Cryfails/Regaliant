//! Read sets, write sets, actions and re-record reasons of a recorded piece (draft 1c).
//!
//! A recorder fills them while it records; the committer checks the read set and applies the
//! actions when it takes the piece.

use super::super::images::{ImageKey, PendingClear, Surface};
use super::super::ranges::Ranges;
use std::collections::{HashMap, HashSet};

/// Why a piece was given back to the committer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    CardData,
    OtherQueue,
    StorageImage,
    Upscaler,
    LodStats,
    DoneWait,
    Home,
    ImageCreate,
    PipelineMissing,
    ImageReload,
    HeldPage,
    UploadFailed,
    ListFull,
    Panic,
    Horizon,
    CmdChanged,
    UploadOverCardData,
    NoImport,
    WalkMiss,
}

/// Why the committer dropped a recorder's result and recorded the piece itself (draft 1c, step
/// 4; the order is the order of the checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rerecord {
    /// `tune::generation()` moved since the piece started.
    TuneChanged,
    /// `mem::MAP_GEN` moved.
    MapChanged,
    /// `images::LOOKUP_GEN` moved.
    ImageMap,
    /// An image the piece used has a fast clear or an overwrite pending in the image cache.
    ImagePending,
    /// Something pushed or written after the claim overlaps a range the piece read on the CPU.
    CardData,
    /// A CP effect or a CPU write of the committer after the claim overlaps a placed range.
    EffectOverlap,
}

pub const RERECORDS: usize = 6;

impl Rerecord {
    pub const ALL: [Rerecord; RERECORDS] = [Rerecord::TuneChanged, Rerecord::MapChanged, Rerecord::ImageMap, Rerecord::ImagePending, Rerecord::CardData, Rerecord::EffectOverlap];

    pub fn name(self) -> &'static str {
        match self {
            Rerecord::TuneChanged => "TuneChanged",
            Rerecord::MapChanged => "MapChanged",
            Rerecord::ImageMap => "ImageMap",
            Rerecord::ImagePending => "ImagePending",
            Rerecord::CardData => "CardData",
            Rerecord::EffectOverlap => "EffectOverlap",
        }
    }
}

/// What a recorder read, and the generations it recorded under.
#[derive(Default)]
pub struct ReadSet {
    /// The guest ranges it read on the CPU (stage reads, textures, snapshots, chain words, ...).
    pub cpu: Ranges,
    /// The front end 2 ranges it placed without an upload.
    pub placed: Ranges,
    /// The images its commands used.
    pub image_keys: Vec<ImageKey>,
    /// `tune::generation()`, `mem::MAP_GEN` and `images::LOOKUP_GEN` at its start.
    pub tune_gen: u64,
    pub map_gen: u64,
    pub lookup_gen: u64,
    /// The targets it bound with metadata: (image, metadata address, clear words). The committer
    /// claims them as `Exec::claim_meta` does, after finding no fast clear pending elsewhere.
    pub metas: Vec<(ImageKey, u64, [u32; 2])>,
}

/// What its batches write.
#[derive(Default)]
pub struct WriteSet {
    /// The union of the batches' `Closed.writes`.
    pub gpu: Ranges,
}

/// What the committer applies for a recorded piece, in this order, once its batches are pushed.
#[derive(Default)]
pub struct Actions {
    /// Its own image-cache notes: fast clears pending and images overwritten (`apply_held`).
    pub clears: HashMap<ImageKey, PendingClear>,
    pub over: HashSet<ImageKey>,
    /// The render targets it bound through the image cache's slow path (`Images::bind_note`).
    pub targets: Vec<Surface>,
    /// The LOD banks it lent to textures: (bank, texture, carried).
    pub lod: Vec<(u8, u64, bool)>,
}

impl Actions {
    pub fn is_empty(&self) -> bool {
        self.clears.is_empty() && self.over.is_empty() && self.targets.is_empty() && self.lod.is_empty()
    }
}
