//! Read the static single-mask list from title memory.

use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TraceId {
    pub(super) reason: &'static str,
    pub(super) next_rva: u32,
}

impl TraceId {
    const fn new(reason: &'static str, next_rva: u32) -> Self {
        Self { reason, next_rva }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GameField<T> {
    Read(T),
    Unreadable(TraceId),
}

impl<T> GameField<T> {
    fn sampled(value: Option<T>, trace: TraceId) -> Self {
        match value {
            Some(value) => Self::Read(value),
            None => Self::Unreadable(trace),
        }
    }

    pub(super) fn get(&self) -> Result<&T, TraceId> {
        match self {
            Self::Read(value) => Ok(value),
            Self::Unreadable(trace) => Err(*trace),
        }
    }
}

const COUNT: TraceId = TraceId::new("section_count", 0xad8be2);
const MASK: TraceId = TraceId::new("visible_mask", 0xad8c20);
const PASS: TraceId = TraceId::new("pass_words", 0xad8cfe);
const MATERIAL: TraceId = TraceId::new("material_run_or_pointer", 0xad8dd3);
const STATE: TraceId = TraceId::new("state_run_or_record", 0xad8e0a);
const ROOT: TraceId = TraceId::new("packed_root_address", 0xad8e19);
const ROOT_MASK: TraceId = TraceId::new("material_root_mask", 0xa23340);
const ROOT_WORDS: TraceId = TraceId::new("packed_root_words", 0xad8e33);
const ARGUMENT: TraceId = TraceId::new("indirect_descriptor_base", 0xad8c77);
pub(super) const ARGUMENT_RECORD: TraceId = TraceId::new("reaching_device_record", 0xad8f11);
pub(super) const INDEXED_INDIRECT_BYTES: u32 = 20;
const TECHNIQUE: TraceId = TraceId::new("technique", 0xa84dea);

pub(super) struct GameMemory<'a> {
    read_bytes: &'a dyn Fn(u64, &mut [u8]) -> Option<()>,
    scratch: RefCell<Vec<u8>>,
}

impl<'a> GameMemory<'a> {
    pub(super) fn new(read_bytes: &'a dyn Fn(u64, &mut [u8]) -> Option<()>) -> Self {
        Self {
            read_bytes,
            scratch: RefCell::new(Vec::new()),
        }
    }

    fn read(&self, start: u64, bytes: &mut [u8]) -> Option<()> {
        if start == 0 || start.checked_add(bytes.len() as u64).is_none() {
            return None;
        }
        (self.read_bytes)(start, bytes)
    }

    fn scalar<const N: usize>(&self, base: u64, offset: u64) -> Option<[u8; N]> {
        if base == 0 {
            return None;
        }
        let mut bytes = [0; N];
        self.read(base.checked_add(offset)?, &mut bytes)?;
        Some(bytes)
    }

    fn array<const N: usize, T>(
        &self,
        base: u64,
        count: usize,
        convert: impl Fn([u8; N]) -> T,
    ) -> Option<Vec<T>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let size = count.checked_mul(N)?;
        if size > 2 * 1024 * 1024 {
            return None;
        }
        let mut scratch = self.scratch.borrow_mut();
        if scratch.len() < size {
            scratch.resize(size, 0);
        }
        let bytes = &mut scratch[..size];
        self.read(base, bytes)?;
        Some(
            bytes
                .chunks_exact(N)
                .map(|bytes| convert(bytes.try_into().unwrap()))
                .collect(),
        )
    }
}

// Preserve the bits of the signed vertex offset in word 3 for comparison.
pub(super) fn read_argument_record(memory: &GameMemory<'_>, start: u64) -> GameField<[u32; 5]> {
    let words = memory.scalar::<{ INDEXED_INDIRECT_BYTES as usize }>(start, 0).map(|bytes| {
        std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
    });
    GameField::sampled(words, ARGUMENT_RECORD)
}

pub(super) const INSTANCE_BINDING: TraceId =
    TraceId::new("instance_binding_unproved", 0x914234);
const INSTANCE_VERSION: TraceId =
    TraceId::new("instance_shader_version_changed", 0xb8ee04);
const INSTANCE_DECLARATION: TraceId =
    TraceId::new("instance_declaration_unreadable", 0x1d0cc2a);
const INSTANCE_STAGE: TraceId =
    TraceId::new("instance_bound_stage_unproved", 0x1d10b90);

// Offsets from CB, including the stage table base at +0x38.
const PRIMITIVE_SLOT: u64 = 0x38 + 2 * 0x70;
const STAGE_SELECTOR: u64 = 0x38 + 0x1a8;

#[derive(Clone, Copy)]
struct InstanceDeclaration {
    header: u64,
    version: u64,
    location: u32,
}

pub(super) struct InstanceBinding(GameField<InstanceDeclaration>);

impl InstanceBinding {
    pub(super) fn new() -> Self {
        Self(GameField::Unreadable(INSTANCE_BINDING))
    }

    pub(super) fn select_material(
        &mut self,
        memory: &GameMemory<'_>,
        encoder: u64,
        cb: u64,
        vertex: u64,
        pixel: u64,
        shader_version: impl Fn() -> u64,
    ) {
        match Self::selected_header(memory, encoder, vertex, pixel) {
            Ok(Some(header)) => self.bind(memory, cb, header, shader_version),
            Ok(None) => {}
            Err(trace) => self.0 = GameField::Unreadable(trace),
        }
    }

    // Match the title's force, dirty and wrapper checks at +0x91420a.
    // A cache hit skips the wrapper loads. Its retained header is still
    // checked against the actual stage slot when the draw is issued.
    fn selected_header(
        memory: &GameMemory<'_>,
        encoder: u64,
        vertex: u64,
        pixel: u64,
    ) -> Result<Option<u64>, TraceId> {
        let flags = memory.scalar::<7>(encoder, 8).ok_or(INSTANCE_BINDING)?;
        if flags[0] & 1 == 0 && flags[6] & 2 == 0 {
            let cached = memory.scalar::<16>(encoder, 0x1b0).ok_or(INSTANCE_BINDING)?;
            if u64::from_le_bytes(cached[..8].try_into().unwrap()) == pixel
                && u64::from_le_bytes(cached[8..].try_into().unwrap()) == vertex
            {
                return Ok(None);
            }
        }
        memory.scalar(vertex, 0).map(u64::from_le_bytes).map(Some).ok_or(INSTANCE_BINDING)
    }

    // At the ordinary pair cache miss, the vertex wrapper supplies the header
    // published by the successful CSDR loader. The slot setter skips equal
    // pointers, so that case can only keep a declaration we already proved.
    fn bind(
        &mut self,
        memory: &GameMemory<'_>,
        cb: u64,
        header: u64,
        shader_version: impl Fn() -> u64,
    ) {
        let version = shader_version();
        let Some(old) = memory.scalar(cb, PRIMITIVE_SLOT).map(u64::from_le_bytes) else {
            self.0 = GameField::Unreadable(INSTANCE_STAGE);
            return;
        };
        if header == 0 {
            self.0 = GameField::Unreadable(INSTANCE_BINDING);
        } else if old == header {
            if let GameField::Read(prior) = self.0 {
                if prior.header != header {
                    self.0 = GameField::Unreadable(INSTANCE_BINDING);
                } else if prior.version != version {
                    self.0 = GameField::Unreadable(INSTANCE_VERSION);
                }
            }
        } else {
            let declaration = (|| {
                let fields = memory.scalar::<0x33>(header, 0x28)?;
                if fields[0x32] != 2 {
                    return None;
                }
                let specials = u64::from_le_bytes(fields[..8].try_into().unwrap());
                let location = if specials == 0 {
                    0
                } else {
                    let data = memory.scalar::<10>(specials, 0x16)?;
                    let end = u16::from_le_bytes(data[..2].try_into().unwrap());
                    let modifier = u64::from_le_bytes(data[2..].try_into().unwrap());
                    if modifier & (1 << 20) != 0 && (1..=32).contains(&end) {
                        0x8c + u32::from(end) - 1
                    } else {
                        0
                    }
                };
                Some(InstanceDeclaration { header, version, location })
            })();
            self.0 = GameField::sampled(declaration, INSTANCE_DECLARATION);
        }
        if shader_version() != version {
            self.0 = GameField::Unreadable(INSTANCE_VERSION);
        }
    }

    pub(super) fn at_issue(
        &mut self,
        memory: &GameMemory<'_>,
        cb: u64,
        shader_version: impl Fn() -> u64,
    ) -> GameField<u32> {
        let declaration = match self.0 {
            GameField::Read(value) => value,
            GameField::Unreadable(reason) => return GameField::Unreadable(reason),
        };
        // The title uses selector | 2. Only slot 2 has the ordinary pair
        // proof. A draw selecting an alternate slot cannot use it.
        if !memory.scalar::<1>(cb, STAGE_SELECTOR).is_some_and(|v| v[0] | 2 == 2) {
            return GameField::Unreadable(INSTANCE_STAGE);
        }
        let header = memory.scalar(cb, PRIMITIVE_SLOT).map(u64::from_le_bytes);
        let reason = if declaration.version != shader_version() {
            INSTANCE_VERSION
        } else if header != Some(declaration.header) {
            INSTANCE_STAGE
        } else {
            return GameField::Read(declaration.location);
        };
        self.0 = GameField::Unreadable(reason);
        GameField::Unreadable(reason)
    }
}

pub(super) const ATTACHMENT_SET: TraceId = TraceId::new("reaching_attachment_set", 0x912080);
pub(super) const COLOR_FORMATS: TraceId = TraceId::new("color_owner_format", 0x9120ac);
pub(super) const DEPTH_FORMAT: TraceId = TraceId::new("depth_owner_format", 0x912429);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConfiguredAttachments {
    pub(super) colors: [u64; 8],
    pub(super) depth: u64,
    pub(super) flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TargetOwner {
    format: u8,
    usage: u8,
    aa: u8,
    extent: Option<[u32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AttachmentInputs {
    pub(super) set: GameField<ConfiguredAttachments>,
    colors: [GameField<Option<TargetOwner>>; 8],
    depth: GameField<Option<TargetOwner>>,
}

impl AttachmentInputs {
    pub(super) const UNREADABLE: Self = Self {
        set: GameField::Unreadable(ATTACHMENT_SET),
        colors: [GameField::Unreadable(ATTACHMENT_SET); 8],
        depth: GameField::Unreadable(ATTACHMENT_SET),
    };

    pub(super) fn color_formats(&self) -> Result<[Option<u8>; 8], TraceId> {
        let mut formats = [None; 8];
        for (format, owner) in formats.iter_mut().zip(&self.colors) {
            *format = owner.get()?.map(|owner| owner.format);
        }
        Ok(formats)
    }

    pub(super) fn depth_format(&self) -> Result<Option<u8>, TraceId> {
        Ok(self.depth.get()?.map(|owner| owner.format))
    }
}

fn target_owner(
    memory: &GameMemory<'_>, address: u64, trace: TraceId,
) -> GameField<Option<TargetOwner>> {
    if address == 0 {
        return GameField::Read(None);
    }
    let Some([format, _, usage, aa]) = memory.scalar(address, 0x60) else {
        return GameField::Unreadable(trace);
    };
    let extent = memory.scalar::<8>(address, 0x264).map(|bytes| {
        [
            u32::from_le_bytes(bytes[..4].try_into().unwrap()),
            u32::from_le_bytes(bytes[4..].try_into().unwrap()),
        ]
    });
    GameField::Read(Some(TargetOwner { format, usage, aa, extent }))
}

fn bound_set_address(memory: &GameMemory<'_>, title: u64, rsp: u64, rbp: u64) -> Option<u64> {
    // The section selector tail-jumps to the walk, keeping the return into
    // the list caller at +0xab630f. Its frame keeps the pass frame pointer.
    if title == 0 || rsp.checked_add(0x758)? != rbp
        || u64::from_le_bytes(memory.scalar(rsp, 0)?) != title.checked_add(0xab630f)?
    {
        return None;
    }
    let frame = memory.scalar::<16>(rbp, 0)?;
    let pass_rbp = u64::from_le_bytes(frame[..8].try_into().unwrap());
    let return_rva = u64::from_le_bytes(frame[8..].try_into().unwrap()).checked_sub(title)?;
    let frame_bytes = match return_rva {
        0xa0a78c | 0xa0a7a9 | 0xa0a7c6 => 0xa0,
        0xa05666 => 0xb0,
        _ => return None,
    };
    if rbp.checked_add(frame_bytes)? != pass_rbp {
        return None;
    }
    // Both callers copied the set from the renderer to this live local and
    // passed its address to the setter. Read that copy rather than its source.
    pass_rbp.checked_sub(0x80)
}

pub(super) fn read_attachments(
    memory: &GameMemory<'_>, title: u64, rsp: u64, rbp: u64,
) -> AttachmentInputs {
    let Some(bytes) = bound_set_address(memory, title, rsp, rbp)
        .and_then(|address| memory.scalar::<80>(address, 0))
    else {
        return AttachmentInputs::UNREADABLE;
    };
    let set = ConfiguredAttachments {
        colors: std::array::from_fn(|i| {
            u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap())
        }),
        depth: u64::from_le_bytes(bytes[0x40..0x48].try_into().unwrap()),
        flags: u32::from_le_bytes(bytes[0x48..0x4c].try_into().unwrap()),
    };
    AttachmentInputs {
        set: GameField::Read(set),
        colors: set.colors.map(|owner| target_owner(memory, owner, COLOR_FORMATS)),
        depth: target_owner(memory, set.depth, DEPTH_FORMAT),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexCache {
    pub(super) force: bool,
    pub(super) address: u64,
    pub(super) width_selector: u8,
}

pub(super) fn read_index_cache(memory: &GameMemory<'_>, encoder: u64) -> GameField<IndexCache> {
    let value = (|| {
        let force = memory.scalar::<1>(encoder, 8)?[0] & 1 != 0;
        let cache = memory.scalar::<9>(encoder, 0x198)?;
        Some(IndexCache {
            force,
            address: u64::from_le_bytes(cache[..8].try_into().unwrap()),
            width_selector: cache[8],
        })
    })();
    GameField::sampled(value, TraceId::new("encoder_index_cache", 0xad8e4f))
}

#[derive(Clone, Copy)]
pub(super) struct GameScope {
    section: u64,
    mask: u64,
    ctx: u64,
    pub(super) draw_index: i32,
}

impl GameScope {
    pub(super) fn single_mask_kind_zero(
        section: u64,
        mask: u64,
        draw: u64,
        ctx: u64,
        memory: &GameMemory<'_>,
    ) -> Option<Self> {
        let draw = memory.scalar::<8>(draw, 0x20)?;
        let kind = i32::from_le_bytes(draw[..4].try_into().unwrap());
        let draw_index = i32::from_le_bytes(draw[4..].try_into().unwrap());
        (kind == 0).then_some(Self {
            section,
            mask,
            ctx,
            draw_index,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Visible {
    pub(super) bit: u16,
    pub(super) ordinal: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PassWord {
    pub(super) visible: Visible,
    pub(super) word: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MaterialRun {
    pub(super) ordinal: u16,
    pub(super) pointer: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StateRun {
    pub(super) ordinal: u16,
    pub(super) address: u64,
    pub(super) record: [u8; 32],
}

impl StateRun {
    pub(super) fn dword(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.record[offset..offset + 4].try_into().unwrap())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PackedRoot {
    pub(super) address: GameField<u64>,
    pub(super) selected: GameField<u32>,
    pub(super) unmodeled_bits: GameField<u32>,
    pub(super) low_words: GameField<[Option<u64>; 10]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Member {
    pub(super) visible: Visible,
    pub(super) qualified: u16,
    pub(super) run: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RunInputs {
    pub(super) material: GameField<MaterialRun>,
    pub(super) state: GameField<StateRun>,
    pub(super) root: PackedRoot,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct WalkInputs {
    pub(super) section: u64,
    pub(super) draw_index: i32,
    pub(super) count: GameField<u16>,
    pub(super) mask_words: GameField<Vec<u64>>,
    pub(super) pass_words: GameField<Vec<PassWord>>,
    pub(super) indirect_base: GameField<Option<u64>>,
    pub(super) technique: GameField<Option<i32>>,
    pub(super) members: GameField<Vec<Member>>,
    pub(super) runs: Vec<RunInputs>,
}

fn material_run(
    starts: &Result<Vec<u16>, TraceId>,
    pointers: &Result<Vec<u64>, TraceId>,
    index: &mut usize,
    bit: u16,
) -> GameField<MaterialRun> {
    let run = (|| {
        let ordinal = advance_run(starts.as_ref().ok()?, index, bit)?;
        let pointer = *pointers.as_ref().ok()?.get(ordinal)?;
        (pointer != 0).then_some(MaterialRun {
            ordinal: ordinal as u16,
            pointer,
        })
    })();
    GameField::sampled(run, MATERIAL)
}

fn state_run(
    starts: &Result<Vec<u16>, TraceId>,
    records: &Result<Vec<[u8; 32]>, TraceId>,
    base: Option<u64>,
    index: &mut usize,
    bit: u16,
) -> GameField<StateRun> {
    let run = (|| {
        let ordinal = advance_run(starts.as_ref().ok()?, index, bit)?;
        let record = *records.as_ref().ok()?.get(ordinal)?;
        let address = base?.checked_add(32 * ordinal as u64)?;
        Some(StateRun {
            ordinal: ordinal as u16,
            address,
            record,
        })
    })();
    GameField::sampled(run, STATE)
}

const BLEND_TECHNIQUE: TraceId = TraceId::new("technique_blend_record", 0xa84e3b);
const BLEND_PRESET: TraceId = TraceId::new("renderer_blend_preset", 0xa84e66);
const BLEND_FIVE: TraceId = TraceId::new("five_target_blend_record", 0xa84e8e);
const BLEND_MATERIAL: TraceId = TraceId::new("published_material_blend_record", 0xa83964);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BlendRecord {
    Broadcast(u32),
    Five([u32; 5]),
}

impl BlendRecord {
    pub(super) fn control(self, target: usize) -> Option<u32> {
        match self {
            Self::Broadcast(word) => Some(word),
            // The five-target setter leaves the remaining slots inherited.
            Self::Five(words) => words.get(target).copied(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlendInputs {
    pub(super) record: GameField<BlendRecord>,
    pub(super) write_masks: GameField<u32>,
}

impl BlendInputs {
    pub(super) fn unreadable(trace: TraceId) -> Self {
        Self {
            record: GameField::Unreadable(trace),
            write_masks: GameField::Unreadable(trace),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlendRun {
    pub(super) first: usize,
    pub(super) inputs: BlendInputs,
}

fn read_blend_record(memory: &GameMemory<'_>, source: u64, trace: TraceId) -> BlendInputs {
    // The title stores controls in the upper dwords of its setter records.
    // No register identifiers, packets or indirect register arrays are used.
    let value = if trace == BLEND_FIVE {
        memory.scalar::<40>(source, 4).map(|bytes| {
            let blend = std::array::from_fn(|target| {
                let offset = target * 8;
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
            });
            let masks = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
            (BlendRecord::Five(blend), masks)
        })
    } else {
        memory.scalar::<8>(source, 4).map(|bytes| {
            let blend = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            let masks = u32::from_le_bytes(bytes[4..].try_into().unwrap());
            (BlendRecord::Broadcast(blend), masks)
        })
    };
    match value {
        Some((record, write_masks)) => BlendInputs {
            record: GameField::Read(record),
            write_masks: GameField::Read(write_masks),
        },
        None => BlendInputs::unreadable(trace),
    }
}

fn material_blend(
    memory: &GameMemory<'_>,
    material: u64,
    technique: i32,
    renderer: &mut Option<Option<u64>>,
    image_base: impl FnOnce() -> u64,
) -> BlendInputs {
    let Some(kinds) = memory.scalar::<16>(material, 0x3d8) else {
        return BlendInputs::unreadable(TraceId::new("material_blend_kind", 0xa84e44));
    };
    let (trace, offset) = if u32::from_le_bytes(kinds[12..16].try_into().unwrap()) == 7 {
        (BLEND_PRESET, if matches!(technique, 4 | 7) { 0x40 } else { 0x28 })
    } else if u32::from_le_bytes(kinds[..4].try_into().unwrap()) == 7 {
        (BLEND_FIVE, 0xfc)
    } else {
        return material.checked_add(0x4b8).map_or(
            BlendInputs::unreadable(BLEND_MATERIAL),
            |source| read_blend_record(memory, source, BLEND_MATERIAL),
        );
    };
    let renderer = *renderer.get_or_insert_with(|| {
        memory.scalar(image_base(), 0x2f0a5f8).map(u64::from_le_bytes).filter(|&p| p != 0)
    });
    renderer.and_then(|p| p.checked_add(offset)).map_or(
        BlendInputs::unreadable(trace),
        |source| read_blend_record(memory, source, trace),
    )
}

pub(super) fn read_blend_runs(
    scope: &GameScope,
    memory: &GameMemory<'_>,
    members: &GameField<Vec<Member>>,
    metadata: u64,
    material_count: u16,
    image_base: impl Fn() -> u64,
) -> GameField<Vec<BlendRun>> {
    let read = || -> Result<Vec<BlendRun>, TraceId> {
        let members = members.get()?;
        if members.is_empty() {
            return Ok(Vec::new());
        }
        let technique = memory.scalar(scope.ctx, 0x138).map(i32::from_le_bytes).ok_or(TECHNIQUE)?;
        if technique == 10 {
            let inputs = memory.scalar(scope.ctx, 0x128).map(u64::from_le_bytes).map_or(
                BlendInputs::unreadable(BLEND_TECHNIQUE),
                |source| read_blend_record(memory, source, BLEND_TECHNIQUE),
            );
            return Ok(vec![BlendRun { first: 0, inputs }]);
        }

        let tables = memory.scalar::<24>(metadata, 0).ok_or(MATERIAL)?;
        let starts = u64::from_le_bytes(tables[..8].try_into().unwrap());
        let pointers = u64::from_le_bytes(tables[16..24].try_into().unwrap());
        let starts = read_starts(memory, Some(starts), Some(material_count), MATERIAL)?;
        let (mut next, mut previous) = (0, None);
        let mut renderer = None;
        let mut runs = Vec::new();
        for (first, member) in members.iter().enumerate() {
            let ordinal = advance_run(&starts, &mut next, member.visible.bit);
            if first != 0 && ordinal == previous {
                continue;
            }
            previous = ordinal;
            let material = ordinal
                .and_then(|run| memory.scalar(pointers, 8 * run as u64))
                .map(u64::from_le_bytes);
            let inputs = material.filter(|&p| p != 0).map_or(
                BlendInputs::unreadable(MATERIAL),
                |material| material_blend(memory, material, technique, &mut renderer, &image_base),
            );
            runs.push(BlendRun { first, inputs });
        }
        Ok(runs)
    };
    read().map_or_else(GameField::Unreadable, GameField::Read)
}

fn advance_run(starts: &[u16], next: &mut usize, bit: u16) -> Option<usize> {
    while starts.get(*next).is_some_and(|&start| start <= bit) {
        *next += 1;
    }
    next.checked_sub(1)
}

fn read_starts(
    memory: &GameMemory<'_>,
    table: Option<u64>,
    len: Option<u16>,
    trace: TraceId,
) -> Result<Vec<u16>, TraceId> {
    let starts = memory
        .array(
            table.ok_or(trace)?,
            usize::from(len.ok_or(trace)?),
            u16::from_le_bytes,
        )
        .ok_or(trace)?;
    starts
        .windows(2)
        .all(|pair| pair[0] <= pair[1])
        .then_some(starts)
        .ok_or(trace)
}

fn read_packed_root(
    memory: &GameMemory<'_>,
    base: Option<u64>,
    material: &GameField<MaterialRun>,
    state: &GameField<StateRun>,
) -> PackedRoot {
    let address = state
        .get()
        .ok()
        .and_then(|run| base?.checked_add(u64::from((run.dword(0x18) << 2) & 0x03ff_fffc)));
    let selected = material
        .get()
        .ok()
        .and_then(|run| memory.scalar(run.pointer, 0x3f4))
        .map(u32::from_le_bytes);
    let low_words = (|| {
        let low = selected? & 0x3ff;
        let words = memory.array(address?, low.count_ones() as usize, u64::from_le_bytes)?;
        Some(std::array::from_fn(|bit| {
            (low & (1 << bit) != 0).then(|| words[(low & ((1 << bit) - 1)).count_ones() as usize])
        }))
    })();
    PackedRoot {
        address: GameField::sampled(address, ROOT),
        selected: GameField::sampled(selected, ROOT_MASK),
        unmodeled_bits: GameField::sampled(selected.map(|mask| mask & !0x3ff), ROOT_MASK),
        low_words: GameField::sampled(low_words, ROOT_WORDS),
    }
}

/// The two run cursors follow the title's ascending accepted bits independently.
fn resolve_runs(
    input: &GameScope,
    memory: &GameMemory<'_>,
    metadata: &[u8; 40],
    passes: &[PassWord],
) -> (Vec<Member>, Vec<RunInputs>) {
    let pointer = |offset| u64::from_le_bytes(metadata[offset..offset + 8].try_into().unwrap());
    let root_base = memory.scalar(input.section, 0x38).map(u64::from_le_bytes);
    let counts = memory.scalar::<4>(input.section, 0x60);
    let material_count = counts.map(|bytes| u16::from_le_bytes(bytes[..2].try_into().unwrap()));
    let state_count = counts.map(|bytes| u16::from_le_bytes(bytes[2..].try_into().unwrap()));
    let material_starts = read_starts(memory, Some(pointer(0)), material_count, MATERIAL);
    let state_starts = read_starts(memory, Some(pointer(8)), state_count, STATE);
    let materials = material_starts
        .as_ref()
        .map_err(|&trace| trace)
        .and_then(|starts| {
            memory
                .array(pointer(0x10), starts.len(), u64::from_le_bytes)
                .ok_or(MATERIAL)
        });
    let states = state_starts
        .as_ref()
        .map_err(|&trace| trace)
        .and_then(|starts| {
            memory
                .array(pointer(0x18), starts.len(), |record: [u8; 32]| record)
                .ok_or(STATE)
        });
    let (mut material_index, mut state_index) = (0, 0);
    let mut members = Vec::new();
    let mut runs: Vec<RunInputs> = Vec::new();
    for pass in passes.iter().filter(|pass| pass.word & 1 != 0) {
        let material = material_run(
            &material_starts,
            &materials,
            &mut material_index,
            pass.visible.bit,
        );
        let state = state_run(
            &state_starts,
            &states,
            Some(pointer(0x18)),
            &mut state_index,
            pass.visible.bit,
        );
        if runs
            .last()
            .is_none_or(|last| last.material != material || last.state != state)
        {
            let root = read_packed_root(
                memory,
                root_base.filter(|base| *base != 0),
                &material,
                &state,
            );
            runs.push(RunInputs {
                material,
                state,
                root,
            });
        }
        members.push(Member {
            visible: pass.visible,
            qualified: members.len() as u16,
            run: runs.len() - 1,
        });
    }
    (members, runs)
}

// The active predictor uses state runs for index setters. Technique and packed
// roots have no compared fields yet. Material pointers are read for the witness
// run summary only.
fn resolve_index_runs(
    input: &GameScope,
    memory: &GameMemory<'_>,
    metadata: &[u8; 40],
    passes: &[PassWord],
    state_count: u16,
) -> (Vec<Member>, Vec<RunInputs>) {
    let table = u64::from_le_bytes(metadata[8..16].try_into().unwrap());
    let base = u64::from_le_bytes(metadata[24..32].try_into().unwrap());
    let starts = read_starts(memory, Some(table), Some(state_count), STATE);
    let records = starts.as_ref().map_err(|&trace| trace).and_then(|starts| {
        memory.array(base, starts.len(), |record: [u8; 32]| record).ok_or(STATE)
    });
    // Material identity only feeds the witness run summary. It is read the
    // same way as in resolve_runs and never changes what is predicted.
    let material_count = memory.scalar::<4>(input.section, 0x60)
        .map(|bytes| u16::from_le_bytes(bytes[..2].try_into().unwrap()));
    let material_starts = read_starts(
        memory, Some(u64::from_le_bytes(metadata[0..8].try_into().unwrap())), material_count, MATERIAL,
    );
    let materials = material_starts.as_ref().map_err(|&trace| trace).and_then(|starts| {
        memory.array(u64::from_le_bytes(metadata[16..24].try_into().unwrap()), starts.len(), u64::from_le_bytes)
            .ok_or(MATERIAL)
    });
    let mut members = Vec::with_capacity(passes.len());
    let mut runs: Vec<RunInputs> = Vec::new();
    let (mut next, mut material_next) = (0, 0);
    for pass in passes.iter().filter(|pass| pass.word & 1 != 0) {
        let state = state_run(&starts, &records, Some(base), &mut next, pass.visible.bit);
        let material = material_run(&material_starts, &materials, &mut material_next, pass.visible.bit);
        if runs.last().is_none_or(|run| run.state != state || run.material != material) {
            runs.push(RunInputs {
                state,
                material,
                root: PackedRoot {
                    address: GameField::Unreadable(ROOT),
                    selected: GameField::Unreadable(ROOT_MASK),
                    unmodeled_bits: GameField::Unreadable(ROOT_MASK),
                    low_words: GameField::Unreadable(ROOT_WORDS),
                },
            });
        }
        members.push(Member {
            visible: pass.visible,
            qualified: members.len() as u16,
            run: runs.len() - 1,
        });
    }
    (members, runs)
}

fn visible_bits(words: &[u64]) -> Vec<Visible> {
    let mut visible = Vec::new();
    for (ordinal, &word) in words.iter().enumerate() {
        let mut word = word;
        while word != 0 {
            let bit = (ordinal * 64 + word.trailing_zeros() as usize) as u16;
            visible.push(Visible {
                bit,
                ordinal: visible.len() as u16,
            });
            word &= word - 1;
        }
    }
    visible
}

struct Membership {
    count: GameField<u16>,
    mask: GameField<Vec<u64>>,
    metadata: Option<[u8; 40]>,
    passes: Result<Vec<PassWord>, TraceId>,
}

fn read_membership(
    input: &GameScope, memory: &GameMemory<'_>, count: GameField<u16>,
    metadata_pointer: impl FnOnce() -> Option<u64>,
) -> Membership {
    let sampled_mask = count.get().and_then(|&count| {
        let mut words = memory
            .array(
                input.mask,
                usize::from(count).div_ceil(64),
                u64::from_le_bytes,
            )
            .ok_or(MASK)?;
        let tail = count % 64;
        if tail != 0 {
            *words.last_mut().ok_or(MASK)? &= u64::MAX >> (64 - tail);
        }
        Ok((visible_bits(&words), words))
    });
    let (visible, mask) = match sampled_mask {
        Ok((bits, words)) => (Ok(bits), GameField::Read(words)),
        Err(trace) => (Err(trace), GameField::Unreadable(trace)),
    };
    let metadata = visible
        .as_ref()
        .ok()
        .filter(|bits| !bits.is_empty())
        .and_then(|_| {
            memory.scalar::<40>(metadata_pointer()?, 0)
        });
    let passes = visible.and_then(|visible| {
        if visible.is_empty() {
            return Ok(Vec::new());
        }
        let pointer = u64::from_le_bytes(metadata.ok_or(PASS)?[32..40].try_into().unwrap());
        with_bytes::<512, _>(memory, pointer, usize::from(*count.get()?) * 4, |words| {
            visible.into_iter().map(|bit| {
                let at = 4 * usize::from(bit.bit);
                PassWord { visible: bit, word: u32::from_le_bytes(words[at..at + 4].try_into().unwrap()) }
            }).collect()
        }).ok_or(PASS)
    });
    Membership { count, mask, metadata, passes }
}

thread_local! {
    static READ_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_bytes<const INLINE: usize, T>(
    memory: &GameMemory<'_>, address: u64, size: usize, use_bytes: impl FnOnce(&[u8]) -> T,
) -> Option<T> {
    if size == 0 {
        return Some(use_bytes(&[]));
    }
    if size <= INLINE {
        let mut local = [0u8; INLINE];
        memory.read(address, &mut local[..size])?;
        return Some(use_bytes(&local[..size]));
    }
    READ_SCRATCH.with(|scratch| {
        if let Ok(mut bytes) = scratch.try_borrow_mut() {
            if bytes.len() < size {
                bytes.resize(size, 0);
            }
            memory.read(address, &mut bytes[..size])?;
            Some(use_bytes(&bytes[..size]))
        } else {
            let mut bytes = vec![0; size];
            memory.read(address, &mut bytes)?;
            Some(use_bytes(&bytes))
        }
    })
}

fn mask_bits(bytes: &[u8], count: u16) -> impl Iterator<Item = usize> + '_ {
    bytes.chunks_exact(8).enumerate().flat_map(move |(i, bytes)| {
        let start = 64 * i;
        let valid = (usize::from(count) - start).min(64);
        let mut bits = u64::from_le_bytes(bytes.try_into().unwrap()) & (u64::MAX >> (64 - valid));
        std::iter::from_fn(move || {
            if bits == 0 { return None; }
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(start + bit)
        })
    })
}

pub(super) fn visible_at_entry(input: &GameScope, memory: &GameMemory<'_>, count: u16) -> Option<bool> {
    let bytes = usize::from(count).div_ceil(64) * 8;
    with_bytes::<64, _>(memory, input.mask, bytes, |mask| mask_bits(mask, count).next().is_some())
}

pub(super) fn count_candidates(
    input: &GameScope, memory: &GameMemory<'_>, count: u16, metadata: u64,
) -> Option<(u64, bool)> {
    let mask_bytes = usize::from(count).div_ceil(64) * 8;
    with_bytes::<64, _>(memory, input.mask, mask_bytes, |mask| {
        let mut visible = mask_bits(mask, count).peekable();
        if visible.peek().is_none() {
            return Some((0, true));
        }
        let pointer = u64::from_le_bytes(memory.scalar(metadata, 0x20)?);
        with_bytes::<512, _>(memory, pointer, usize::from(count) * 4, |passes| {
            let accepted = visible.filter(|&bit| passes[4 * bit] & 1 != 0).count();
            (accepted as u64, false)
        })
    })?
}

#[cfg(test)]
mod native_pass_visibility_tests {
    use super::*;

    #[test]
    fn live_walk_members_reach_the_runs_line() {
        use crate::gpu::native_pass::runs::{Runs, title_members};
        // Index-setter (live) walks must still carry material identity.
        let mut regions: Vec<(u64, Vec<u8>)> = Vec::new();
        let words = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let quads = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        regions.push((0x1060, (2u32 | (1 << 16)).to_le_bytes().to_vec()));
        regions.push((0x2000, 0b1111u64.to_le_bytes().to_vec()));
        regions.push((0x3000, quads(&[0x4000, 0x4100, 0x4200, 0x4300, 0x4400])));
        regions.push((0x4000, words(&[0, 2])));
        regions.push((0x4100, words(&[0])));
        regions.push((0x4200, quads(&[0xa000, 0xb000])));
        regions.push((0x4300, vec![0; 32]));
        regions.push((0x4400, [1u32; 4].iter().flat_map(|x| x.to_le_bytes()).collect()));
        let read = |address: u64, out: &mut [u8]| {
            let (start, bytes) = regions.iter().find(|(start, bytes)| {
                address >= *start && address + out.len() as u64 <= start + bytes.len() as u64
            })?;
            let at = (address - start) as usize;
            out.copy_from_slice(&bytes[at..at + out.len()]);
            Some(())
        };
        let scope = GameScope { section: 0x1000, mask: 0x2000, ctx: 0, draw_index: 0 };
        let inputs = read_live_walk(&scope, &GameMemory::new(&read), 4, 0x3000, 1);
        let title = title_members(&inputs, 5).expect("live walk must have material identity");
        let runs = Runs::walk(title.into_iter().map(|(_, material)| (material, None)));
        let mut out = String::new();
        runs.render("L", &mut out);
        assert!(out.starts_with("NPASS RUNS label=L walks=1 members=4 runs=2 "), "{out}");
    }

    #[test]
    fn five_target_blend_leaves_other_controls_unreadable() {
        let controls = [0x2000_0040u32, 0x2010_0100, 0x4000_0320, 0x8000_0040, 0x2000_0300];
        let mask = 0x1234_5678u32;
        let src = 0x4000 + 0xfc;
        let read = |address, out: &mut [u8]| {
            match address {
                0x33d8 => {
                    out.fill(0);
                    out[..4].copy_from_slice(&7u32.to_le_bytes());
                }
                0x2f0b5f8 => out.copy_from_slice(&0x4000u64.to_le_bytes()),
                at if at == src + 4 => {
                    // Register identifiers are deliberately unrelated to target slots.
                    out.fill(0xff);
                    for (i, control) in controls.iter().enumerate() {
                        out[i * 8..i * 8 + 4].copy_from_slice(&control.to_le_bytes());
                    }
                    out[36..40].copy_from_slice(&mask.to_le_bytes());
                }
                _ => return None,
            }
            Some(())
        };
        let input = material_blend(&GameMemory::new(&read), 0x3000, 2, &mut None, || 0x1000);
        assert_eq!(input.record, GameField::Read(BlendRecord::Five(controls)));
        assert_eq!(input.write_masks, GameField::Read(mask));
        assert_eq!(input.record.get().unwrap().control(5), None);
    }

    #[test]
    fn visible_sample_ignores_empty_masks_and_padding() {
        let words = ((1u64 << 8) | (1u64 << 63)).to_le_bytes();
        let read = |address, out: &mut [u8]| {
            if address != 0x2000 { return None; }
            out.copy_from_slice(&words);
            Some(())
        };
        let memory = GameMemory::new(&read);
        let scope = GameScope { section: 0, mask: 0x2000, ctx: 0, draw_index: 0 };
        assert_eq!(visible_at_entry(&scope, &memory, 0), Some(false));
        assert_eq!(visible_at_entry(&scope, &memory, 8), Some(false));
        assert_eq!(visible_at_entry(&scope, &memory, 9), Some(true));
        assert_eq!(visible_at_entry(&GameScope { mask: 0, ..scope }, &memory, 9), None);
    }
}

pub(super) fn read_walk(input: &GameScope, memory: &GameMemory<'_>) -> WalkInputs {
    read_walk_fields(input, memory, None)
}

pub(super) fn read_live_walk(
    input: &GameScope, memory: &GameMemory<'_>, count: u16, metadata: u64, state_count: u16,
) -> WalkInputs {
    read_walk_fields(input, memory, Some((count, metadata, state_count)))
}

fn read_walk_fields(
    input: &GameScope, memory: &GameMemory<'_>, live: Option<(u16, u64, u16)>,
) -> WalkInputs {
    let count = GameField::sampled(
        live.map(|(count, _, _)| count)
            .or_else(|| memory.scalar(input.section, 0x64).map(u16::from_le_bytes)),
        COUNT,
    );
    let Membership { count, mask, metadata, passes } = read_membership(input, memory, count, || {
        live.map(|(_, metadata, _)| metadata)
            .or_else(|| memory.scalar(input.section, 0x50).map(u64::from_le_bytes))
    });
    let indirect = match mask.get() {
        Ok(words) if words.iter().all(|&word| word == 0) => GameField::Read(None),
        Ok(_) => GameField::sampled(
            memory.scalar(input.section, 0x40).map(u64::from_le_bytes).map(Some),
            ARGUMENT,
        ),
        Err(trace) => GameField::Unreadable(trace),
    };
    let (members, runs) = match &passes {
        Ok(passes) if passes.iter().any(|pass| pass.word & 1 != 0) => match &metadata {
            Some(metadata) => {
                let (members, runs) = match live {
                    Some((_, _, state_count)) => resolve_index_runs(input, memory, metadata, passes, state_count),
                    None => resolve_runs(input, memory, metadata, passes),
                };
                (GameField::Read(members), runs)
            }
            None => (GameField::Unreadable(PASS), Vec::new()),
        },
        Ok(_) => (GameField::Read(Vec::new()), Vec::new()),
        Err(trace) => (GameField::Unreadable(*trace), Vec::new()),
    };
    let technique = match &members {
        GameField::Read(members) if members.is_empty() => GameField::Read(None),
        GameField::Read(_) if live.is_some() => GameField::Unreadable(TECHNIQUE),
        GameField::Read(_) => GameField::sampled(
            memory
                .scalar(input.ctx, 0x138)
                .map(i32::from_le_bytes)
                .map(Some),
            TECHNIQUE,
        ),
        GameField::Unreadable(trace) => GameField::Unreadable(*trace),
    };
    WalkInputs {
        section: input.section,
        draw_index: input.draw_index,
        count,
        mask_words: mask,
        pass_words: passes.map_or_else(GameField::Unreadable, GameField::Read),
        indirect_base: indirect,
        technique,
        members,
        runs,
    }
}
