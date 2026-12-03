use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::game::{GameField, GameMemory, TraceId};
use super::super::span::Mailbox;
use super::sites::{self, Abi, Fingerprint, HookArgs, Sites};
use super::state::{self, Loss, Snapshot, VersionFields};
use super::{GroupStates, ProjectedGroups};

pub(in crate::gpu::native_pass) trait GroupState: VersionFields {
    fn versions_mut(states: &mut GroupStates) -> &mut Self::Frozen;
    fn project_state<'a>(states: &GroupStates, cache: &'a ProjectedGroups) -> Option<&'a Self>;
}

pub(in crate::gpu::native_pass) struct CaptureFailure {
    pub(super) reason: Loss,
    pub(super) state_invalidated: bool,
    pub(super) encoder: Option<u64>,
    pub(super) first: bool,
}

impl From<Loss> for CaptureFailure {
    fn from(reason: Loss) -> Self {
        Self { reason, state_invalidated: false, encoder: None, first: true }
    }
}

impl CaptureFailure {
    pub(super) fn for_encoder(reason: Loss, encoder: u64) -> Self {
        Self { encoder: (encoder != 0).then_some(encoder), ..reason.into() }
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct ReaderSite<S> {
    pub(in crate::gpu::native_pass) code: Fingerprint,
    pub(in crate::gpu::native_pass) abi: Abi,
    pub(in crate::gpu::native_pass) handler: fn(&HookArgs<'_>, &Capture<S>) -> Result<(), CaptureFailure>,
}

pub(in crate::gpu::native_pass) struct Capture<S> {
    epoch: u64,
    mapping: u64,
    state: PhantomData<fn() -> S>,
}

impl<S: GroupState> Capture<S> {
    pub(in crate::gpu::native_pass) fn mapping(&self) -> u64 {
        self.mapping
    }

    pub(in crate::gpu::native_pass) fn new(epoch: u64) -> Self {
        Self {
            epoch,
            mapping: crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire),
            state: PhantomData,
        }
    }

    pub(in crate::gpu::native_pass) fn apply(&self, encoder: u64, event: impl FnOnce(&mut S, u64)) -> Result<(), CaptureFailure> {
        state::apply(encoder, self.epoch, self.mapping, event).map_err(|failure| CaptureFailure {
            reason: failure.why, state_invalidated: true, encoder: Some(encoder), first: failure.first,
        })
    }

    pub(in crate::gpu::native_pass) fn read<const N: usize>(&self, address: u64) -> Option<[u8; N]> {
        let mut bytes = [0; N];
        self.copy(address, &mut bytes)?;
        Some(bytes)
    }

    pub(in crate::gpu::native_pass) fn copy(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
        state::read(address, bytes, self.mapping)
    }

    // A caller still has to prove the staging range and its lifetime.
    pub(in crate::gpu::native_pass) fn copy_staging(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
        state::read_bytes(address, bytes, self.mapping, true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ClearEvent {
    pub(in crate::gpu::native_pass) sequence: u64,
    pub(in crate::gpu::native_pass) flags: u32,
    pub(in crate::gpu::native_pass) color_bits: [u32; 4],
    pub(in crate::gpu::native_pass) depth_bits: u32,
    pub(in crate::gpu::native_pass) stencil: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct StageSelection {
    pub(in crate::gpu::native_pass) wrapper: u64,
    pub(in crate::gpu::native_pass) header: ObjectLifetime,
    pub(in crate::gpu::native_pass) slot: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SelectedStages {
    pub(in crate::gpu::native_pass) vertex: Option<StageSelection>,
    pub(in crate::gpu::native_pass) pixel: Option<StageSelection>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ExportMasks {
    pub(in crate::gpu::native_pass) color_components: [u8; 8],
    pub(in crate::gpu::native_pass) depth: bool,
    pub(in crate::gpu::native_pass) stencil: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct BoundView {
    pub(in crate::gpu::native_pass) view: ObjectLifetime,
    pub(in crate::gpu::native_pass) backing: ObjectLifetime,
    pub(in crate::gpu::native_pass) format: ash::vk::Format,
    pub(in crate::gpu::native_pass) aspects: ash::vk::ImageAspectFlags,
    pub(in crate::gpu::native_pass) base_mip: u32,
    pub(in crate::gpu::native_pass) levels: u32,
    pub(in crate::gpu::native_pass) base_layer: u32,
    pub(in crate::gpu::native_pass) layers: u32,
    pub(in crate::gpu::native_pass) samples: ash::vk::SampleCountFlags,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum FieldState<T> {
    #[default]
    Unseen,
    Read(T),
    Unreadable(TraceId),
    AtSubmission,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum ShaderStage {
    Vertex,
    Pixel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ProgramOrigin {
    pub(in crate::gpu::native_pass) header: u64,
    pub(in crate::gpu::native_pass) from: u64,
    pub(in crate::gpu::native_pass) through: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum HeaderInput {
    WaveSize(u8),
    InputAddress(u32),
    ColorExportFormats([u8; 8]),
    EarlyTests { enabled: bool, exports: super::shader::ExportKinds },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Value {
    Bool(bool),
    U32(u32),
    U64(u64),
    I32(i32),
    Address(u64),
    FloatBits(u32),
    Format(Option<i32>),
    Formats([Option<i32>; 8]),
    Extent(u32, u32),
    View(Option<BoundView>),
    Stage(Option<StageSelection>),
    ShaderStage { stage: ShaderStage, header: u64, entry: u64 },
    Interpolation(super::shader::Interpolation),
    HeaderPair { stage: ShaderStage, origin: ProgramOrigin, input: HeaderInput },
    Exports(ExportMasks),
    Stream(super::streams::StreamValue),
    ConsoleReset { value: bool, source: &'static str },
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) enum Source {
    Title,
    CardData,
    HeaderPair,
    ConsoleReset(super::super::setters::Field),
}

impl Source {
    pub(in crate::gpu::native_pass) fn label(self) -> &'static str {
        match self {
            Self::Title => "1",
            Self::CardData => "2",
            Self::HeaderPair => "header_pair",
            Self::ConsoleReset(_) => "console_reset",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu::native_pass) enum Face {
    Front,
    Back,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) enum LowerLeaf {
    Missing(&'static str),
    ColorFormats,
    ColorFormat(u8),
    DepthStencilFormat,
    RenderingExtent,
    IndexBase,
    IndexCount,
    IndexWidth,
    ArgumentBase,
    ArgumentOffset,
    RawArgument(u8),
    InstanceLocation,
    WriteMasks,
    Topology,
    PrimitiveRestart,
    RasterizerDiscard,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct Field {
    pub(in crate::gpu::native_pass) name: &'static str,
    pub(in crate::gpu::native_pass) source: Source,
    pub(in crate::gpu::native_pass) slot: Option<u8>,
    pub(in crate::gpu::native_pass) face: Option<Face>,
    pub(in crate::gpu::native_pass) next_rva: u32,
    pub(in crate::gpu::native_pass) lower: LowerLeaf,
    pub(in crate::gpu::native_pass) resolve: Option<fn(&FrozenMember<'_>, &GameMemory<'_>) -> GameField<Value>>,
}

pub(in crate::gpu::native_pass) struct Group {
    pub(in crate::gpu::native_pass) name: &'static str,
    pub(in crate::gpu::native_pass) sites: fn() -> Sites,
    pub(in crate::gpu::native_pass) fields: &'static [Field],
    pub(in crate::gpu::native_pass) project: fn(&Field, &FrozenMember<'_>) -> FieldState<Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct WalkTitle {
    pub(in crate::gpu::native_pass) section: u64,
    pub(in crate::gpu::native_pass) descriptor: u64,
    pub(in crate::gpu::native_pass) context: u64,
    pub(in crate::gpu::native_pass) encoder: u64,
    pub(in crate::gpu::native_pass) cb: u64,
}

pub(in crate::gpu::native_pass) struct FrozenMember<'a> {
    pub(in crate::gpu::native_pass) walk: WalkTitle,
    pub(in crate::gpu::native_pass) bit: u16,
    pub(in crate::gpu::native_pass) state: &'a Snapshot<GroupStates>,
    pub(in crate::gpu::native_pass) entry: &'a Snapshot<GroupStates>,
    pub(in crate::gpu::native_pass) shader_modifier: Option<u64>,
    pub(in crate::gpu::native_pass) polygon_mode: Option<u32>,
    pub(in crate::gpu::native_pass) indirect: Result<super::indirect::RecordCopy, super::indirect::Failure>,
    pub(super) groups: ProjectedGroups,
    pub(super) inherited: ProjectedGroups,
}

impl FrozenMember<'_> {
    pub(in crate::gpu::native_pass) fn group<S: GroupState>(&self) -> Option<&S> {
        S::project_state(self.state.values(), &self.groups)
    }

    pub(in crate::gpu::native_pass) fn inherited<S: GroupState>(&self) -> Option<&S> {
        S::project_state(self.entry.values(), &self.inherited)
    }

    pub(in crate::gpu::native_pass) fn value(&self, field: &Field, result: FieldState<Value>) -> GameField<Value> {
        match result {
            FieldState::Unseen => GameField::Unreadable(TraceId {
                next_rva: field.next_rva, ..self.state.unset
            }),
            FieldState::Read(value) => GameField::Read(value),
            FieldState::Unreadable(trace) => GameField::Unreadable(trace),
            FieldState::AtSubmission => GameField::Unreadable(TraceId {
                reason: "reaching_submission_version", next_rva: field.next_rva,
            }),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ObjectLifetime {
    pub(in crate::gpu::native_pass) address: u64,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Publication {
    pub(in crate::gpu::native_pass) object: ObjectLifetime,
    sequence: u64,
    key: ReceiptKey,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReceiptKey {
    pub(super) generation: u64,
    pub(super) mapping: u64,
}

impl ReceiptKey {
    pub(super) fn reaches(self, epoch: u64) -> bool {
        if self.generation == sites::REGISTRATION_GENERATION {
            sites::registration_reaches(epoch)
        } else {
            self.generation == epoch
        }
    }
}

struct Receipt<T> {
    published: Publication,
    loss: u64,
    value: T,
}

/// An address has no meaning until its constructor and publication are joined.
/// Each group chooses its own domain and passes the proved lifetime at lookup.
pub(in crate::gpu::native_pass) struct ObjectReceipts<T, const N: usize> {
    slots: Box<[Mailbox<Option<Receipt<T>>>]>,
    live: AtomicU64,
    sequence: AtomicU64,
    loss: AtomicU64,
}

impl<T: Clone, const N: usize> ObjectReceipts<T, N> {
    pub(in crate::gpu::native_pass) fn new() -> Self {
        Self {
            slots: (0..N).map(|_| state::occupied_slot(None)).collect(),
            live: AtomicU64::new(0),
            sequence: AtomicU64::new(1),
            loss: AtomicU64::new(0),
        }
    }

    fn access<R>(
        &self, address: u64, run: impl FnOnce(&mut Option<Receipt<T>>) -> Result<R, Loss>,
    ) -> Result<R, Loss> {
        if address == 0 || N == 0 {
            return Err(Loss::Encoder);
        }
        let index = (address >> 3) as usize % N;
        self.slots[index].try_update(run).unwrap_or_else(|| {
            self.loss.fetch_add(1, Relaxed);
            Err(Loss::Busy)
        })
    }

    pub(super) fn create(&self, address: u64, key: ReceiptKey, value: T) -> Result<Publication, Loss> {
        self.access(address, |slot| {
            if slot.as_ref().is_some_and(|old| old.published.key.generation > key.generation || old.published.key.mapping > key.mapping) {
                return Err(Loss::Generation);
            }
            if slot.as_ref().is_some_and(|old| old.published.key == key && old.published.object.address != address) {
                return Err(Loss::Full);
            }
            let generation = self.sequence.fetch_add(1, Relaxed);
            let published = Publication { object: ObjectLifetime { address, generation }, sequence: generation, key };
            if slot.is_none() { self.live.fetch_add(1, Relaxed); }
            *slot = Some(Receipt { published, loss: self.loss.load(Relaxed), value });
            Ok(published)
        })
    }

    pub(super) fn publish(&self, prior: Publication, key: ReceiptKey, value: T) -> Result<Publication, Loss> {
        self.access(prior.object.address, |slot| {
            let Some(entry) = slot.as_mut().filter(|e| {
                e.published.key == key && e.published == prior && e.loss == self.loss.load(Relaxed)
            }) else { return Err(Loss::Generation) };
            entry.published.sequence = self.sequence.fetch_add(1, Relaxed);
            entry.value = value;
            Ok(entry.published)
        })
    }

    pub(super) fn read(&self, proof: Publication, epoch: u64, mapping: u64) -> Result<T, Loss> {
        self.access(proof.object.address, |slot| {
            slot.as_ref().filter(|entry| {
                entry.published.key.reaches(epoch) && entry.published.key.mapping == mapping && entry.published == proof && entry.loss == self.loss.load(Relaxed)
            }).map(|entry| entry.value.clone()).ok_or(Loss::Generation)
        })
    }

    pub(super) fn memory_usage(&self, index_bytes: usize) -> super::super::memory::Usage {
        super::super::memory::Usage::new(
            self.live.load(Relaxed) as usize, size_of_val(&*self.slots) + index_bytes,
        )
    }

    pub(super) fn retire(&self, object: ObjectLifetime, key: ReceiptKey) -> Result<(), Loss> {
        self.access(object.address, |slot| {
            if slot.as_ref().is_some_and(|entry| entry.published.key == key && entry.published.object == object) {
                *slot = None;
                self.live.fetch_sub(1, Relaxed);
                Ok(())
            } else {
                Err(Loss::Generation)
            }
        })
    }
}
