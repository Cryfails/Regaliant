//! Read sets, write sets, actions and give-back reasons of a recorded piece.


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

/// A range with the word generations of its pages.
#[derive(Clone, Debug, Default)]
pub struct CpuRead {
    pub addr: u64,
    pub len: u64,
    pub gens: Vec<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct ReadSet {
    pub cpu: Vec<CpuRead>,
    /// Ranges placed as valid with no upload.
    pub mirror_valid: Vec<(u64, u64)>,
    /// (version id, range).
    pub versions_read: Vec<(u64, (u64, u64))>,
    pub image_keys: Vec<u64>,
    pub note_gen: u64,
    pub lookup_gen: u64,
    pub pending_gen: u64,
    pub map_gen: u64,
    /// (range, hash).
    pub cmd_words: Vec<((u64, u64), u64)>,
}

#[derive(Clone, Debug, Default)]
pub struct WriteSet {
    pub gpu: Vec<(u64, u64)>,
    pub cpu_effects: Vec<(u64, u64)>,
    pub fe2_inval: Vec<(u64, u64)>,
}

/// What the committer applies for a recorded segment. Payloads are added
/// with the slices that fill them.
pub enum Action {
    ImageNotes,
    ForwardWritten,
    PrecacheInvalidate,
    LabelPromise,
    LastWrite,
    ReplayNote,
    LodBound,
    LodReport,
    CpEffect { write: Option<(u64, u64)>, end_of_pipe: bool },
    BatchableMark,
    MetaBind,
    Flip,
    SubmissionEnd(u64),
    TrackNotes,
    /// Resolved at push.
    OrderAfterCpu,
}

/// One closed batch in one slot with its actions. The batch itself
/// (`Packed`) is added by the recorder slice.
pub struct Segment {
    pub actions: Vec<Action>,
}

/// What a recorder hands to the committer.
pub struct PieceResult {
    pub segments: Vec<Segment>,
    pub reads: ReadSet,
    pub writes: WriteSet,
    /// The last committed piece id when the recorder started.
    pub base: u64,
    pub gave_back: Option<Reason>,
}
