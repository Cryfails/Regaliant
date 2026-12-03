//! Store and R-RES interfaces. All input values come from the native record.

use ash::vk;

use super::derive::{DerivedRun, Index, ProgramShape, card};
use super::record::{NotOwned, ROOT_SLOTS, RootSlot, StateRun, View};
use super::shaders::GraphicsShaders;

pub const MAX_PUSH: usize = 64;
pub const INFO_DWORDS: usize = rdna::translate::RES_INFO_DWORDS as usize;

#[derive(Clone, Copy)]
pub struct ProgramPlan<'a> {
    pub vertex: StagePlan<'a>,
    pub pixel: Option<StagePlan<'a>>,
    pub empty_vertex_input: bool,
    pub reads_draw_index: bool,
}

#[derive(Clone, Copy)]
pub struct Program<'a> {
    pub shaders: GraphicsShaders,
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub plan: ProgramPlan<'a>,
}

/// Implement against an immutable startup store. Lookup must never wait,
/// compile, allocate, or retain the caller's record.
pub trait ProgramSource {
    fn lookup(&self, key: ProgramShape) -> Option<Program<'_>>;
}

#[derive(Clone, Copy)]
pub struct StagePlan<'a> {
    pub code_hash: u64,
    pub dwords: u16,
    /// Byte offset in the two-dword push constant range, 0 for VS, 4 for FS.
    pub sgpr_pc: u8,
    /// Binding for the whole storage ring in the program's push set.
    pub sgpr_binding: u32,
    pub words: &'a [SgprWord],
    pub resources: &'a [ResourceRead],
}

#[derive(Clone, Copy)]
pub struct SgprWord {
    pub dst: u16,
    pub src: Word,
}

#[derive(Clone, Copy)]
pub enum Word {
    RootAddress { high: bool },
    StreamAddress { high: bool },
    SlotAddress { bit: u8, high: bool },
    Slot { bit: u8, byte: u32 },
    Stream { entry: u8, dword: u8 },
}

#[derive(Clone, Copy)]
pub enum ResourceLocation {
    Slot { bit: u8, byte: u32 },
    Stream { entry: u8 },
}

#[derive(Clone, Copy)]
pub enum ResourceKind {
    Buffer,
    Image,
    Sampler { compare: bool },
}

#[derive(Clone, Copy)]
pub struct ResourceRead {
    pub kind: ResourceKind,
    pub location: ResourceLocation,
    pub binding: u32,
    pub info_dst: Option<u16>,
    /// None when the capture predates resource write metadata.
    pub written: Option<bool>,
    /// Some(false) is Buffer, Some(true) is Global.
    pub global: Option<bool>,
}

/// Class P facts in translation-plan order, before mapping to descriptor slots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceWriteBits {
    pub written: bool,
    /// None for resources other than Buffer and Global.
    pub global: Option<bool>,
}

#[derive(Clone, Copy)]
pub struct StageResourceFacts<'a> {
    pub code_hash: u64,
    /// None means this stage has no captured metadata, even if it binds resources.
    pub write_bits: Option<&'a [ResourceWriteBits]>,
}

#[derive(Clone, Copy)]
pub struct Resolved<T> {
    pub descriptor: T,
    /// Translator resource info, derived from the accepted resource binding.
    pub info: [u32; INFO_DWORDS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedView {
    pub handle: vk::ImageView,
    pub layout: vk::ImageLayout,
}

/// This is CPU work once per state run, a stage 1 limit like the indirect
/// copy. Translated shaders consume SgprData and individual descriptors and
/// do not walk the game's tables on the card.
///
/// Return only GPU-ready, already retained handles. A miss must return
/// promptly. On a recording thread these methods cannot wait, lock, or allocate.
pub trait ResourceResolver {
    fn buffer(&self, _vsharp: [u32; 4]) -> Option<Resolved<vk::DescriptorBufferInfo>> {
        None
    }
    fn image(&self, _tsharp: [u32; 8]) -> Option<Resolved<ResolvedView>> {
        None
    }
    fn sampler(&self, _ssharp: [u32; 4], _compare: bool) -> Option<Resolved<vk::Sampler>> {
        None
    }
    fn index(&self, _range: Index) -> Option<vk::DescriptorBufferInfo> {
        None
    }
    fn attachment(&self, _view: View) -> Option<ResolvedView> {
        None
    }
}

#[derive(Clone, Copy)]
pub(super) enum Descriptor {
    Sgpr(u32),
    Buffer(u32, vk::DescriptorBufferInfo),
    Image(u32, ResolvedView),
    Sampler(u32, vk::Sampler),
}

impl Descriptor {
    pub fn binding(self) -> u32 {
        match self {
            Self::Sgpr(i) | Self::Buffer(i, _) | Self::Image(i, _) | Self::Sampler(i, _) => i,
        }
    }
}

pub(super) struct Descriptors {
    words: [Descriptor; MAX_PUSH],
    len: usize,
}

impl Descriptors {
    pub fn new() -> Self {
        Self {
            words: [Descriptor::Sgpr(0); MAX_PUSH],
            len: 0,
        }
    }

    pub fn items(&self) -> &[Descriptor] {
        &self.words[..self.len]
    }

    fn push(&mut self, desc: Descriptor, limit: usize) -> Result<(), NotOwned> {
        if self.len >= limit.min(MAX_PUSH) {
            return Err(NotOwned::reason("push_descriptor_capacity"));
        }
        if self.items().iter().any(|d| d.binding() == desc.binding()) {
            return Err(NotOwned::reason("program_descriptor_alias"));
        }
        self.words[self.len] = desc;
        self.len += 1;
        Ok(())
    }
}

const SLOT_FIELDS: [&str; ROOT_SLOTS.len()] = [
    "slot.constants",
    "slot.material",
    "slot.mesh",
    "slot.resources",
    "slot.instances",
];

fn slot<'a>(run: &StateRun<'a>, bit: u8) -> Result<RootSlot<'a>, NotOwned> {
    let i = ROOT_SLOTS
        .iter()
        .position(|&b| b == bit)
        .ok_or(NotOwned::reason("program_root_slot"))?;
    card(run.slots[i], SLOT_FIELDS[i])
}

fn slot_words<const N: usize>(input: &StateRun<'_>, bit: u8, byte: u32) -> Result<[u32; N], NotOwned> {
    let bytes = slot(input, bit)?.bytes;
    let at = byte as usize;
    let bytes = bytes.get(at..at + N * 4).ok_or(NotOwned::reason("root_slot_bounds"))?;
    Ok(std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap())
    }))
}

fn lower_word(input: &StateRun<'_>, run: DerivedRun, word: Word) -> Result<u32, NotOwned> {
    let stream = run.stream.expect("derived stream");
    let address_word = |addr, high| if high { (addr >> 32) as u32 } else { addr as u32 };
    Ok(match word {
        Word::RootAddress { high } => address_word(run.root, high),
        Word::StreamAddress { high } => address_word(stream.pointer, high),
        Word::SlotAddress { bit, high } => address_word(slot(input, bit)?.address, high),
        Word::Slot { bit, byte } => slot_words::<1>(input, bit, byte)?[0],
        Word::Stream { entry, dword } => stream
            .vsharp
            .get(usize::from(entry))
            .and_then(|v| v.get(usize::from(dword)))
            .copied()
            .ok_or(NotOwned::reason("program_vertex_stream"))?,
    })
}

fn resource_words<const N: usize>(
    input: &StateRun<'_>,
    run: DerivedRun,
    location: ResourceLocation,
) -> Result<[u32; N], NotOwned> {
    match location {
        ResourceLocation::Slot { bit, byte } => slot_words(input, bit, byte),
        ResourceLocation::Stream { entry } => run
            .stream
            .expect("derived stream")
            .vsharp
            .get(usize::from(entry))
            .and_then(|v| v.as_slice().try_into().ok())
            .ok_or(NotOwned::reason("program_vertex_stream")),
    }
}

pub(super) fn lower_stage(
    input: &StateRun<'_>,
    run: DerivedRun,
    stage: StagePlan<'_>,
    resolver: &impl ResourceResolver,
    words: &mut [u32],
    descs: &mut Descriptors,
    limit: usize,
) -> Result<(), NotOwned> {
    descs.push(Descriptor::Sgpr(stage.sgpr_binding), limit)?;
    for &SgprWord { src, dst } in stage.words {
        *words
            .get_mut(usize::from(dst))
            .ok_or(NotOwned::reason("program_sgpr_layout"))? = lower_word(input, run, src)?;
    }
    for &resource in stage.resources {
        let binding = resource.binding;
        let (descriptor, info) = match resource.kind {
            ResourceKind::Buffer => {
                let resolved = resolver
                    .buffer(resource_words(input, run, resource.location)?)
                    .filter(|r| r.descriptor.buffer != vk::Buffer::null() && r.descriptor.range != 0)
                    .ok_or(NotOwned::reason("resolver_buffer"))?;
                (Descriptor::Buffer(binding, resolved.descriptor), resolved.info)
            }
            ResourceKind::Image => {
                let resolved = resolver
                    .image(resource_words(input, run, resource.location)?)
                    .filter(|r| r.descriptor.handle != vk::ImageView::null())
                    .ok_or(NotOwned::reason("resolver_image"))?;
                (Descriptor::Image(binding, resolved.descriptor), resolved.info)
            }
            ResourceKind::Sampler { compare } => {
                let resolved = resolver
                    .sampler(resource_words(input, run, resource.location)?, compare)
                    .filter(|r| r.descriptor != vk::Sampler::null())
                    .ok_or(NotOwned::reason("resolver_sampler"))?;
                (Descriptor::Sampler(binding, resolved.descriptor), resolved.info)
            }
        };
        descs.push(descriptor, limit)?;
        if let Some(dst) = resource.info_dst {
            let at = usize::from(dst);
            words
                .get_mut(at..at + INFO_DWORDS)
                .ok_or(NotOwned::reason("program_sgpr_layout"))?
                .copy_from_slice(&info);
        }
    }
    Ok(())
}
