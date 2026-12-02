//! Read sets, write sets, actions and re-record reasons of a recorded piece (draft 1c).
//!
//! A recorder fills them while it records; the committer checks the read set and applies the
//! actions when it takes the piece.

use super::super::images::{ImageKey, PendingClear, StoreNote, Surface};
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
    /// A version the piece was served is not confirmed (its inputs were written, it read through a
    /// version that was not confirmed, its batch was not found, the executor's entry differs).
    VersionRefused,
    /// A write ended a version the piece was served, between its dispatch and the reader.
    VersionEnded,
    /// Something pushed or written after the claim overlaps a range the piece read on the CPU.
    CardData,
    /// A CP effect or a CPU write of the committer after the claim overlaps a placed range.
    EffectOverlap,
    /// A page the piece uploads is held by front end 4 now (S5): the copy would put stale words over
    /// the mirror's newer ones.
    UploadHeld,
    /// A page the piece uploads is written by an unfinished batch of the other device queue (S5,
    /// `tune core2_up` 1; at 2 the first batch is ordered after that batch instead).
    UploadOtherQueue,
    /// A fast clear the piece adopted from the shared image cache (`tune core2_aclr` 1) is not as it was
    /// adopted (taken, changed, or an overwrite pending), or the clear words it used differ now.
    ClearChanged,
    /// Lane PASS (`tune core2_pass` 1): a write of the committer's own, made by a committer-packet run of the
    /// piece after it was checked, overlaps a CPU read of a later segment (check 4g from the piece's
    /// check on, over what that segment read).
    SegCardData,
    /// Lane PASS: a CP effect or a CPU write after the piece's check, over a range a later segment placed.
    SegEffect,
    /// Lane PASS: a later segment was served a version (check 4f) that a write after the piece's check ended.
    SegVersion,
}

pub const RERECORDS: usize = 14;

impl Rerecord {
    pub const ALL: [Rerecord; RERECORDS] = [Rerecord::TuneChanged, Rerecord::MapChanged, Rerecord::ImageMap, Rerecord::ImagePending, Rerecord::VersionRefused, Rerecord::VersionEnded, Rerecord::CardData, Rerecord::EffectOverlap, Rerecord::UploadHeld, Rerecord::UploadOtherQueue, Rerecord::ClearChanged, Rerecord::SegCardData, Rerecord::SegEffect, Rerecord::SegVersion];

    pub fn name(self) -> &'static str {
        match self {
            Rerecord::TuneChanged => "TuneChanged",
            Rerecord::MapChanged => "MapChanged",
            Rerecord::ImageMap => "ImageMap",
            Rerecord::ImagePending => "ImagePending",
            Rerecord::VersionRefused => "VersionRefused",
            Rerecord::VersionEnded => "VersionEnded",
            Rerecord::CardData => "CardData",
            Rerecord::EffectOverlap => "EffectOverlap",
            Rerecord::UploadHeld => "UploadHeld",
            Rerecord::UploadOtherQueue => "UploadOtherQueue",
            Rerecord::ClearChanged => "ClearChanged",
            Rerecord::SegCardData => "SegCardData",
            Rerecord::SegEffect => "SegEffect",
            Rerecord::SegVersion => "SegVersion",
        }
    }
}

/// Core2 X3S: one snapshot copy a recorder made (`Exec::snapshot_as`): the guest range it covers, where
/// the copy lives, where it sits in the recorder's CPU read list, and the code that asked for it.
#[derive(Clone, Debug)]
pub struct X3sSnap {
    /// The guest range the snapshot was taken for.
    pub base: u64,
    pub size: u64,
    /// The guest address the copy starts at (`base` rounded down to 16); `copy` holds that byte.
    pub al: u64,
    /// The address of the copy's first byte in the snapshot segment.
    pub copy: usize,
    /// The index of its entry in the recorder's CPU read list.
    pub hidx: usize,
    /// File and line of the caller of the snapshot.
    pub caller: (&'static str, u32),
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
    /// The words it was served from planner versions, one entry per version (draft 1g point 2).
    pub versions: Vec<VRead>,
    /// `tune core2_x3n` (counting): the CPU reads by kind (`rr3::KINDS`) with the sequence at the read
    /// (address, bytes, kind, sequence), the sequence at the end of the record, the image cache's
    /// pending generation at its start, and the placed ranges as (start, length). Empty or 0 while
    /// the tune was 0 at the record.
    pub cpu_tags: Vec<(u64, u64, u8, u64)>,
    pub rec_end_seq: u64,
    pub pend_gen0: u64,
    pub raw_placed: Vec<(u64, u64)>,
    /// Lane fclr (`tune core2_aclr`): the shared fast clears it adopted, each as it was when adopted. The
    /// committer checks they are unchanged and takes them (`Images::take_adopted`), last of its checks.
    pub adopted: Vec<(ImageKey, PendingClear)>,
    /// Lane fclr: the clear words it used for an adopted clear whose metadata it did not bind itself
    /// (metadata address, words); the committer checks the cache holds them still.
    pub words: Vec<(u64, [u32; 2])>,
    /// Lane DCL: the first-use record: each image whose first use came at a resolving site with nothing of its
    /// own noted, with the number of metadata claims (`metas`) made before that use. Empty while
    /// `core2_aclr` is below 2 and `core2_x3i` is 0.
    pub first: Vec<(ImageKey, u32)>,
    /// Lane DCL (`tune core2_aclr` 2): the adopted clears it left to the committer (a subset of `adopted`),
    /// resolved by the committer before the piece's batches (`Images::take_at_commit`).
    pub defer: Vec<super::super::images::Defer>,
    /// Core2 X3S (`tune core2_x3s` 1 or 2 when the piece began): true when `snaps` and `cpu_ns` are
    /// complete. Else a CardData hit over this piece is never tested for a patch.
    pub x3s: bool,
    /// The snapshot copies it made, in the order made.
    pub snaps: Vec<X3sSnap>,
    /// The CPU reads (`cpu`) that are not snapshots: every entry of the recorder's read list but the
    /// snapshots'.
    pub cpu_ns: Ranges,
}

/// What a piece took from one planner version: the version, its piece, the ranges (merged), the
/// latest reader packet, and whether the version is the piece's own.
pub struct VRead {
    pub vid: u64,
    pub piece: u64,
    pub ranges: Ranges,
    pub pkt: u64,
    pub own: bool,
    /// A compute queue's version (S3b-4): then `vid` is its id, `piece` is 0, and the queue and the
    /// sequence the check uses (`p0`) are its fields.
    pub foreign: Option<std::sync::Arc<super::cplan::CVersion>>,
}

/// What its batches write.
#[derive(Default)]
pub struct WriteSet {
    /// The union of the batches' `Closed.writes`.
    pub gpu: Ranges,
    /// The position write log of a piece that made versions (packet, address, bytes), in the order
    /// the writes were noted; empty otherwise (draft 1g point 4).
    pub wlog: Vec<(u64, u64, u64)>,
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
    /// Its storage image bindings, marked in this order (`Images::apply_stores`).
    pub stores: Vec<StoreNote>,
}

impl Actions {
    pub fn is_empty(&self) -> bool {
        self.clears.is_empty() && self.over.is_empty() && self.targets.is_empty() && self.lod.is_empty() && self.stores.is_empty()
    }
}
