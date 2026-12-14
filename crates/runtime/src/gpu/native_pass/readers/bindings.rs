use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use super::super::game::TraceId;
use super::Loss;
use super::sites::{Abi, Fingerprint, HookArgs};
use super::slots;
use super::streams;
use crate::gpu::native_pass::direct::record::ROOT_SLOTS;
use super::types::{
    Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value,
};

const ROOT_SITE: u64 = 0x9819d0;
const ROOT_RETURN: u64 = 0xad8e38;
/// Return of the root call in the row consumer `0xab57d0`, taken only with its frame proven.
const ROW_RETURN: u64 = 0xab586f;
const COPY_WRAPPER: u64 = 0x9131c0;
const COPY_BODY: u64 = 0x912e60;
const MATERIAL_COPY: u64 = 0x914e10;
const FORWARD_RETURN: u64 = 0x9131ce;
const FORWARD_OUTER_RETURN: u64 = 0x20;
const STATIC_MASK: u32 = 0x14b;
const OPTIONAL_MASK: u32 = 0x290;
const MATERIAL_BIT: u8 = 4;
const MATERIAL_POOL_BYTES: u32 = 0x400000;
const TEXTURE_DESCRIPTOR_BYTES: u32 = 32;

const ROOT_FRAME: TraceId = trace("bindings_material_run", 0xad8dd3);
const ROOT_MASK: TraceId = trace("bindings_static_root_mask", 0xa839b2);
const ROOT_ZERO: TraceId = trace("bindings_g8_root_identity", 0xa23059);
const SUBMITTED_ORDER: TraceId = trace("bindings_g1_submitted_order", 0xa08ae0);
const RESOURCE_COPY_GAP: TraceId = trace("bindings_g2_resource_copy_receipt", 0xa00d6b);
const MATERIAL_COPY_GAP: TraceId = trace("bindings_g3_material_copy_receipt", 0xaac8dd);
const MATERIAL_BLOCK: TraceId = trace("bindings_g3_material_block_bounds", 0xa82567);
const MATERIAL_ABSENT: TraceId = trace("bindings_no_material_textures", 0xa8241d);
const DESCRIPTOR_OFFSET: TraceId = trace("bindings_g5_g9_reload_descriptor_offset", 0xa857a2);
const VERTEX_STREAM: TraceId = trace("bindings_g6_vertex_stream", 0xa23318);

const fn trace(reason: &'static str, next_rva: u32) -> TraceId {
    TraceId { reason, next_rva }
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct State {
    root: Option<Root>,
}

super::state::version_fields!(
    root: Option<Root>,
);

#[derive(Clone, Copy, PartialEq)]
struct Root {
    epoch: u64,
    section: u64,
    sequence: u64,
    layout: Result<Layout, TraceId>,
    // Present only while the `stream_receipts` switch is on.
    stream: Option<streams::Receipt>,
    /// The walk's own call values, for the direct run input. A row's root call has none.
    walk: Result<WalkCall, TraceId>,
    /// The ticket of the slot bytes and material kept at this call (`slots::take`), when armed.
    record: Result<u64, TraceId>,
}

/// What the title held at a walk's root call: the root array (`RSI`), the state run record
/// `S = R15 + RBX` and the inline index V# at `S+8`, read once at the call.
#[derive(Clone, Copy, PartialEq)]
struct WalkCall {
    root: u64,
    run: u64,
    inline: [u32; 4],
}

const ROW_CALL: TraceId = trace("root_call_is_row", 0xab586f);
const INLINE_UNREAD: TraceId = trace("root_call_inline_unread", 0xad8e38);
const ROOT_UNSEEN: TraceId = trace("root_call_unseen", 0xad8e38);

#[derive(Clone, Copy, PartialEq)]
struct Layout {
    mask: u32,
    material: Result<MaterialBlock, TraceId>,
    /// The material the walk frame selected.
    pointer: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MaterialBlock {
    address: u64,
    bytes: u32,
}

pub(super) const SITES: &[ReaderSite<State>] = &[
    site(ROOT_SITE, 6, 0x82d75a35aabe38aa, capture_root),
    site(COPY_WRAPPER, 5, 0x0c3a1f7669bc43c3, observe_copy_wrapper),
    site(MATERIAL_COPY, 6, 0x82d75a35aabe38aa, capture_copy),
    site(COPY_BODY, 6, 0x82d75a35aabe38aa, capture_copy),
    // Optional sites of the `stream_receipts` switch, off unless it is on.
    site(streams::RETIRE_SITE, 6, 0x82d75b35aabe3a5d, capture_stream_setter),
    site(streams::BIND_SITE, 5, 0xd5d4864d3195db6a, capture_stream_bind),
];

const fn site(
    rva: u64,
    len: usize,
    hash: u64,
    handler: fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>,
) -> ReaderSite<State> {
    ReaderSite {
        code: Fingerprint { rva, len, hash },
        abi: Abi {
            xmm: 0,
            prologue_stack_bytes: 0,
        },
        handler,
    }
}

pub(super) const CALLERS: &[Fingerprint] = &[
    // The walk prologue, run selection and root call establish the live
    // section, material ordinal, metadata and root arguments.
    Fingerprint {
        rva: 0xad8bc0,
        len: 0x278,
        hash: 0x849424f828990224,
    },
    // Argument setup and calls. The wrapper also proves the nested stack
    // offset and the unchanged arguments at its call into the copy body.
    Fingerprint {
        rva: 0xa00d24,
        len: 0x4c,
        hash: 0xfb6cd11741ca5bce,
    },
    Fingerprint {
        rva: 0xa04788,
        len: 0x5b,
        hash: 0xb4a7281a28fd8252,
    },
    Fingerprint {
        rva: 0xaac8b8,
        len: 0x2a,
        hash: 0x18c6a95970d3b08c,
    },
    Fingerprint {
        rva: 0xaad298,
        len: 0x2a,
        hash: 0xdca23f8c7d6b8b0a,
    },
    Fingerprint {
        rva: COPY_WRAPPER,
        len: 0x0e,
        hash: 0xa3a7e67ae841ebd9,
    },
];

pub(super) const FIELDS: &[Field] = &[
    leaf(
        "slot.layout",
        Source::Title,
        ROOT_MASK,
        "no_binding_layout_receipt",
    ),
    leaf(
        "stream.selection",
        Source::CardData,
        VERTEX_STREAM,
        "no_vertex_stream_receipt",
    ),
    leaf(
        "slot.sampler_constants",
        Source::CardData,
        SUBMITTED_ORDER,
        "no_sampler_constants_receipt",
    ),
    leaf(
        "slot.generation",
        Source::CardData,
        SUBMITTED_ORDER,
        "no_material_generation_receipt",
    ),
];

const fn leaf(name: &'static str, source: Source, next: TraceId, lower: &'static str) -> Field {
    Field {
        name,
        source,
        slot: None,
        face: None,
        next_rva: next.next_rva,
        lower: LowerLeaf::Missing(lower),
        resolve: None,
    }
}

// The group uses statically initialized storage.
pub(super) fn install() {}

pub(super) fn capture(
    site: &ReaderSite<State>,
    args: &HookArgs<'_>,
    capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

fn return_rva(args: &HookArgs<'_>, capture: &Capture<State>, from_entry: u64) -> Result<u64, Loss> {
    let stack = args
        .entry_rsp()
        .and_then(|sp| sp.checked_add(from_entry))
        .ok_or(Loss::Mapping)?;
    let address = u64::from_le_bytes(capture.read(stack).ok_or(Loss::Mapping)?);
    Ok(address
        .checked_sub(crate::jobidle::image_base())
        .unwrap_or(u64::MAX))
}

fn capture_root(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let returned = return_rva(args, capture, 0)
        .map_err(|why| CaptureFailure::for_encoder(why, args.gpr(7)))?;
    if returned != ROOT_RETURN && returned != ROW_RETURN {
        return Ok(());
    }
    let section = args.gpr(13);
    // A row draw has no walk frame: its consumer frame must be proven from the stack, else the layout
    // refuses by the frame name. Its root call has its own receipt and record (streams::row_root), so no
    // stream receipt rides in the walk's state.
    let row = returned == ROW_RETURN;
    let (frame, join) = if row {
        let join = read_row_join(args, capture);
        (join.map(|join| (join.material, join.mask)), Some((row_regs(args), join)))
    } else {
        (read_frame(args, capture), None)
    };
    // The row path's gate is one relaxed load with the switch off and two unarmed, and reads nothing.
    if let Some((regs, join)) = join {
        streams::row_root(
            args.epoch,
            super::super::span::producer,
            || row_call(regs, &join),
            &mut |address: u64, bytes: &mut [u8]| capture.copy(address, bytes),
            streams::renderer_global(),
        );
    }
    // RSI is the root. The state run record is S = R15 + RBX.
    let stream = (!row && streams::enabled()).then(|| {
        streams::capture(
            args.epoch,
            &mut |address: u64, bytes: &mut [u8]| capture.copy(address, bytes),
            streams::Run {
                root: args.gpr(6),
                kind: streams::Kind::Walk { run: args.gpr(15).wrapping_add(args.gpr(3)) },
                mask: frame.ok().map(|(_, mask)| mask),
                renderer: streams::renderer_global(),
            },
        )
    });
    let layout = read_layout(args, capture, frame);
    let record = if row { Err(ROW_CALL) } else { root_record(args, capture, layout) };
    // One 16-byte read a walk root call: the V# the title's inline setter at `+ad8e38` takes next.
    let walk = if row {
        Err(ROW_CALL)
    } else {
        let run = args.gpr(15).wrapping_add(args.gpr(3));
        capture.read::<16>(run.wrapping_add(8)).map(|bytes| WalkCall {
            root: args.gpr(6),
            run,
            inline: std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())),
        }).ok_or(INLINE_UNREAD)
    };
    capture.apply(args.gpr(7), |state, sequence| {
        state.root = Some(Root {
            epoch: args.epoch,
            section,
            sequence,
            layout,
            stream,
            walk,
            record,
        });
    })
}

/// The slot bytes and the material the title held at a walk's root call, kept for the walk's close.
/// One read of each witnessed slot extent a call, armed with the `stream_receipts` switch.
fn root_record(args: &HookArgs<'_>, capture: &Capture<State>, layout: Result<Layout, TraceId>) -> Result<u64, TraceId> {
    if !streams::enabled() {
        return Err(slots::UNARMED);
    }
    let layout = layout?;
    let root = args.gpr(6);
    let slot = |i: usize| -> Result<slots::SlotRef, TraceId> {
        let extent = slots::EXTENTS[i];
        if extent == slots::Extent::Unwitnessed {
            return Err(slots::UNWITNESSED);
        }
        let offset = slot_offset(layout.mask, ROOT_SLOTS[i]).ok_or(slots::ABSENT)?;
        let address = root
            .checked_add(offset)
            .and_then(|at| capture.read::<8>(at))
            .map(u64::from_le_bytes)
            .filter(|&address| address != 0)
            .ok_or(slots::POINTER)?;
        let len = match extent {
            slots::Extent::Bytes(len) => len,
            _ => {
                let block = layout.material?;
                if block.address != address {
                    return Err(slots::MATERIAL_ADDRESS);
                }
                if block.bytes > slots::MATERIAL_CAPACITY {
                    return Err(slots::OVER);
                }
                block.bytes
            }
        };
        Ok(slots::SlotRef { address, len })
    };
    let record = slots::RootRecord { material: layout.pointer, mask: layout.mask, slots: std::array::from_fn(slot) };
    slots::record(args.epoch, record, &mut |address: u64, bytes: &mut [u8]| capture.copy(address, bytes))
}

// +ac33e0/6. RDI=set, RSI=new table array. The array it replaces sits at
// set+0x58 and is retired by the title through +903460.
fn capture_stream_setter(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    streams::note_setter(args.epoch, &mut |address: u64, bytes: &mut [u8]| capture.copy(address, bytes), args.gpr(7), args.gpr(6));
    Ok(())
}

// +ad8e6f/5. RSI=index base, R15D=count, R14=encoder. Taken only when the
// encoder's cached base differs, as in the title.
fn capture_stream_bind(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let bind = streams::observe_bind(
        args.epoch,
        &mut |address: u64, bytes: &mut [u8]| capture.copy(address, bytes),
        streams::renderer_global(),
        args.gpr(6),
        args.gpr(15) as u32,
    );
    capture.apply(args.gpr(14), |state, _| {
        if let Some(stream) = state.root.as_mut().and_then(|root| root.stream.as_mut()) {
            stream.bind = Some(bind);
        }
    })
}

// The frame gives the material and its slot mask. RBP is still the walk
// frame. R10 holds the section metadata table.
fn read_frame(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(u64, u32), TraceId> {
    let ordinal = args
        .gpr(5)
        .checked_sub(0x5c)
        .and_then(|at| capture.read(at))
        .map(u32::from_le_bytes)
        .and_then(|ordinal| ordinal.checked_sub(1))
        .filter(|&ordinal| ordinal < u32::from(u16::MAX))
        .ok_or(ROOT_FRAME)?;
    let material = (|| {
        let at = args.gpr(10).checked_add(0x10)?;
        let table = u64::from_le_bytes(capture.read(at)?);
        (table != 0).then_some(())?;
        let material =
            u64::from_le_bytes(capture.read(table.checked_add(u64::from(ordinal) * 8)?)?);
        (material != 0).then_some(material)
    })()
    .ok_or(ROOT_FRAME)?;
    let mask = material
        .checked_add(0x3f4)
        .and_then(|at| capture.read(at))
        .map(u32::from_le_bytes)
        .ok_or(ROOT_MASK)?;
    Ok((material, mask))
}

/// What the row consumer's registers at the root call claim (entry of `0x9819d0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowRegs {
    /// RBP: the consumer frame F.
    frame: u64,
    /// RBX: the encoder owner C.
    owner: u64,
    /// RDI: the encoder E.
    encoder: u64,
    /// RSI: the root table.
    root: u64,
    /// R13: the part P.
    part: u64,
    /// R15: the row.
    row: u64,
    /// R12: the material the consumer already read.
    material: u64,
    /// R14D: the slot mask it already read.
    mask: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowJoin {
    slot: u8,
    material: u64,
    mask: u32,
}

type RowRead<'a> = dyn FnMut(u64, &mut [u8]) -> Option<()> + 'a;

/// Returns of the Spot function's three calls into the consumer, with the slot each passes.
const SPOT_RETURNS: [(u64, u64); 3] = [(0xa1302a, 0), (0xa13041, 1), (0xa13084, 3)];
const FRAME_SLOT_BELOW: u64 = 0x730;
const FRAME_OWNER_BELOW: u64 = 0x718;

/// Proves the row consumer frame from the game's own stack words, or refuses `bindings_material_run`. The
/// address of the return alone proves nothing: F's return word must be one of the Spot returns, F's slot word
/// must agree with it, F's owner word must be RBX, `u64[C]` must be RDI, and the row must name the part.
fn row_join(image: u64, regs: RowRegs, read: &mut RowRead<'_>) -> Result<RowJoin, TraceId> {
    fn word(read: &mut RowRead<'_>, at: Option<u64>) -> Option<u64> {
        let mut raw = [0; 8];
        read(at?, &mut raw)?;
        Some(u64::from_le_bytes(raw))
    }
    let RowRegs { frame, owner, encoder, root, part, row, material: claimed, mask: claimed_mask } = regs;
    (|| {
        if frame == 0 || owner == 0 || encoder == 0 || root == 0 || part == 0 || row == 0 {
            return None;
        }
        let returned = word(read, frame.checked_add(8))?.checked_sub(image)?;
        let slot = SPOT_RETURNS.iter().find(|(address, _)| *address == returned)?.1;
        if word(read, frame.checked_sub(FRAME_SLOT_BELOW))? != slot
            || word(read, frame.checked_sub(FRAME_OWNER_BELOW))? != owner
            || word(read, Some(owner))? != encoder
            || word(read, row.checked_add(8))? != part
        {
            return None;
        }
        let geometry = word(read, Some(part))?;
        let material = word(read, geometry.checked_add(0x20))?;
        // The consumer already holds the material in R12 and its mask in R14D: both must agree with the words.
        if material == 0 || material != claimed {
            return None;
        }
        let mut mask = [0; 4];
        read(material.checked_add(0x3f4)?, &mut mask)?;
        let mask = u32::from_le_bytes(mask);
        (mask == claimed_mask).then_some(RowJoin { slot: slot as u8, material, mask })
    })()
    .ok_or(ROOT_FRAME)
}

fn row_regs(args: &HookArgs<'_>) -> RowRegs {
    RowRegs {
        frame: args.gpr(5),
        owner: args.gpr(3),
        encoder: args.gpr(7),
        root: args.gpr(6),
        part: args.gpr(13),
        row: args.gpr(15),
        material: args.gpr(12),
        mask: args.gpr(14) as u32,
    }
}

fn read_row_join(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<RowJoin, TraceId> {
    row_join(crate::jobidle::image_base(), row_regs(args), &mut |address: u64, bytes: &mut [u8]| {
        capture.copy(address, bytes)
    })
}

/// The row root call as the stream table's record takes it: the game's own words the draw's guard is matched
/// on (encoder E, owner C, Spot slot, row R, part P) and the root and mask the call already holds. A frame that
/// was not proven gives none, and the record of this producer is invalidated.
fn row_call(regs: RowRegs, join: &Result<RowJoin, TraceId>) -> Option<streams::RowCall> {
    let join = join.as_ref().ok()?;
    Some(streams::RowCall {
        key: streams::RowKey {
            encoder: regs.encoder,
            owner: regs.owner,
            slot: u64::from(join.slot),
            row: regs.row,
            part: regs.part,
        },
        root: regs.root,
        mask: join.mask,
    })
}

fn read_layout(
    args: &HookArgs<'_>,
    capture: &Capture<State>,
    frame: Result<(u64, u32), TraceId>,
) -> Result<Layout, TraceId> {
    let (pointer, mask) = frame?;
    let root = args.gpr(6);
    let read_word = |offset| {
        if root == 0 {
            return None;
        }
        capture
            .read(root.checked_add(offset)?)
            .map(u64::from_le_bytes)
    };
    validate_layout(mask, read_word)?;
    let material = slot_offset(mask, MATERIAL_BIT).map_or(Err(MATERIAL_ABSENT), |offset| {
        let dimensions = pointer
            .checked_add(0x510)
            .and_then(|at| capture.read::<8>(at))
            .ok_or(MATERIAL_BLOCK)?;
        let size = u32::from_le_bytes(dimensions[..4].try_into().unwrap());
        let count = u32::from_le_bytes(dimensions[4..].try_into().unwrap());
        let address = read_word(offset).ok_or(MATERIAL_BLOCK)?;
        material_block(address, size, count)
    });
    Ok(Layout { mask, material, pointer })
}

fn material_block(address: u64, size: u32, count: u32) -> Result<MaterialBlock, TraceId> {
    if count == 0 {
        return Err(MATERIAL_ABSENT);
    }
    let descriptors = count
        .checked_mul(TEXTURE_DESCRIPTOR_BYTES)
        .ok_or(MATERIAL_BLOCK)?;
    let parameter_bytes = size.checked_sub(descriptors).ok_or(MATERIAL_BLOCK)?;
    if address == 0 || size > MATERIAL_POOL_BYTES {
        return Err(MATERIAL_BLOCK);
    }
    let rounded = (size + 15) & !15;
    // Dirty flush and periodic refresh use the exact prefix. Reload
    // subtracts the descriptor bytes from the rounded block size.
    if parameter_bytes != rounded - descriptors {
        return Err(DESCRIPTOR_OFFSET);
    }
    address
        .checked_add(u64::from(rounded))
        .ok_or(MATERIAL_BLOCK)?;
    Ok(MaterialBlock {
        address,
        bytes: rounded,
    })
}

fn validate_layout(mask: u32, read_word: impl FnOnce(u64) -> Option<u64>) -> Result<u32, TraceId> {
    if mask & !OPTIONAL_MASK != STATIC_MASK {
        return Err(ROOT_MASK);
    }
    if read_word(0).is_none_or(|pointer| pointer == 0) {
        return Err(ROOT_ZERO);
    }
    Ok(mask)
}

fn slot_offset(mask: u32, bit: u8) -> Option<u64> {
    let flag = 1u32.checked_shl(u32::from(bit))?;
    (mask & flag != 0).then(|| 8 * u64::from((mask & (flag - 1)).count_ones()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyKind {
    Resource,
    Constants,
    Material,
}

fn forwarded_kind(outer_return: u64) -> Option<CopyKind> {
    match outer_return {
        0xa00d70 => Some(CopyKind::Resource),
        0xa047e3 => Some(CopyKind::Constants),
        _ => None,
    }
}

fn copy_kind(site: u64, caller: u64, outer: u64) -> Option<CopyKind> {
    match (site, caller) {
        (COPY_BODY, FORWARD_RETURN) => forwarded_kind(outer),
        (MATERIAL_COPY, 0xaac8e2) | (COPY_BODY, 0xaad2c2) => Some(CopyKind::Material),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyCall {
    encoder: u64,
    staging: u64,
    destination: u64,
    bytes: u64,
}

impl CopyCall {
    fn from_args(args: &HookArgs<'_>) -> Option<Self> {
        Self::new(args.gpr(7), args.gpr(1), args.gpr(6), args.gpr(8) as u32)
    }

    fn new(encoder: u64, staging: u64, destination: u64, dwords: u32) -> Option<Self> {
        if encoder == 0 || staging == 0 || destination == 0 || dwords == 0 {
            return None;
        }
        let bytes = u64::from(dwords) * 4;
        staging.checked_add(bytes)?;
        destination.checked_add(bytes)?;
        Some(Self {
            encoder,
            staging,
            destination,
            bytes,
        })
    }

    fn staging_window(self, block: MaterialBlock) -> Option<std::ops::Range<u64>> {
        let offset = block.address.checked_sub(self.destination)?;
        let end = offset.checked_add(u64::from(block.bytes))?;
        (end <= self.bytes).then(|| self.staging + offset..self.staging + end)
    }
}

fn observe_copy_wrapper(
    args: &HookArgs<'_>,
    capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    if forwarded_kind(return_rva(args, capture, 0)?).is_some() {
        CopyCall::from_args(args).ok_or(Loss::Encoder)?;
    }
    // The verified wrapper forwards these arguments unchanged. Retain the
    // event at the body, where it is observed once.
    Ok(())
}

fn capture_copy(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let caller = return_rva(args, capture, 0)?;
    let outer = if args.site == COPY_BODY && caller == FORWARD_RETURN {
        return_rva(args, capture, FORWARD_OUTER_RETURN)?
    } else {
        0
    };
    let Some(kind) = copy_kind(args.site, caller, outer) else {
        return Ok(());
    };
    let receipt = CopyCall::from_args(args).ok_or(Loss::Encoder)?;
    if let Err(loss) = COPIES[kind as usize].record(args.epoch, receipt) {
        // A missing copy receipt affects bindings. It does not invalidate
        // the independent encoder setter state.
        super::metrics::note_loss(args.epoch, loss, args.site);
    }
    Ok(())
}

const COPY_CAPACITY: usize = 4096;
const WRITING: u64 = 1 << 63;

// Ticket order is only a storage identity. Submission must supply the queue,
// submission and position before any two tickets can be ordered for a draw.
struct CopyLog<const N: usize> {
    reserved: AtomicU64,
    slots: [CopySlot; N],
}

struct CopySlot {
    ticket: AtomicU64,
    words: [AtomicU64; 4],
}

impl<const N: usize> CopyLog<N> {
    const fn new() -> Self {
        Self {
            reserved: AtomicU64::new(0),
            slots: [const {
                CopySlot {
                    ticket: AtomicU64::new(0),
                    words: [const { AtomicU64::new(0) }; 4],
                }
            }; N],
        }
    }

    fn record(&self, epoch: u64, receipt: CopyCall) -> Result<(), Loss> {
        let previous = self.reserved.load(Relaxed);
        let previous_epoch = previous >> 32;
        if previous_epoch > epoch {
            return Err(Loss::Generation);
        }
        let index = if previous_epoch == epoch {
            previous as u32 as usize
        } else {
            0
        };
        let slot = self.slots.get(index).ok_or(Loss::Full)?;
        let ticket = (epoch << 32) | (index as u64 + 1);
        self.reserved
            .compare_exchange(previous, ticket, Relaxed, Relaxed)
            .map_err(|_| Loss::Busy)?;

        let old = slot.ticket.load(Relaxed);
        if old & WRITING != 0 || old >= ticket {
            return Err(Loss::Busy);
        }
        slot.ticket
            .compare_exchange(old, ticket | WRITING, Acquire, Relaxed)
            .map_err(|_| Loss::Busy)?;
        for (word, value) in slot.words.iter().zip([
            receipt.encoder,
            receipt.staging,
            receipt.destination,
            receipt.bytes,
        ]) {
            word.store(value, Release);
        }
        slot.ticket.store(ticket, Release);
        Ok(())
    }

    fn receipt(&self, ticket: u64) -> Option<CopyCall> {
        let index = (ticket as u32).checked_sub(1)? as usize;
        let slot = self.slots.get(index)?;
        if slot.ticket.load(Acquire) != ticket {
            return None;
        }
        let [encoder, staging, destination, bytes] =
            slot.words.each_ref().map(|word| word.load(Acquire));
        // A new epoch can reuse the slot while it is read.
        (slot.ticket.load(Acquire) == ticket).then_some(CopyCall {
            encoder,
            staging,
            destination,
            bytes,
        })
    }

    fn latest(&self, epoch: u64) -> Option<CopyCall> {
        let ticket = self.reserved.load(Relaxed);
        (ticket >> 32 == epoch)
            .then(|| self.receipt(ticket))
            .flatten()
    }
}

static COPIES: [CopyLog<COPY_CAPACITY>; 3] = [const { CopyLog::new() }; 3];

fn reaching_root(state: Option<&State>, member: &FrozenMember<'_>) -> Option<Root> {
    // A material change forces a root call. Reject a root carried
    // from an earlier walk even if it belonged to the same section.
    state.and_then(|state| state.root).filter(|root| {
        root.section == member.walk.section && root.sequence > member.entry.sequence
    })
}

/// The kept 176-byte stream table of this member's root call, read-only, for the CP side and the C2-W mapping.
/// The title receipt only compares; the draw never takes its value from here.
#[allow(dead_code)]
pub(super) fn stream_table(
    state: Option<&State>,
    member: &FrozenMember<'_>,
) -> Result<streams::StreamTable, streams::TableRefusal> {
    let root = reaching_root(state, member);
    streams::stream_table_now(root.and_then(|root| root.stream).as_ref())
}

/// The title's root call that reached this member in its own walk, for the direct run input. The
/// receipt's slot 0 comparison rides along; it is read from the same call and never computed here.
pub(super) fn walk_call(state: Option<&State>, member: &FrozenMember<'_>) -> Result<RootCall, TraceId> {
    let root = reaching_root(state, member).ok_or(ROOT_UNSEEN)?;
    let call = root.walk?;
    Ok(RootCall {
        sequence: root.sequence,
        root: call.root,
        run: call.run,
        inline: call.inline,
        slot0: root.stream.and_then(|stream| stream.slot0_equal),
    })
}

/// The ticket of the slot bytes and material kept at the root call that reached this member.
pub(super) fn walk_record(state: Option<&State>, member: &FrozenMember<'_>) -> Result<u64, TraceId> {
    reaching_root(state, member).ok_or(ROOT_UNSEEN)?.record
}

use crate::gpu::native_pass::direct::members::RootCall;

pub(super) fn project(
    field: &Field,
    state: Option<&State>,
    member: &FrozenMember<'_>,
) -> FieldState<Value> {
    let root = reaching_root(state, member);
    match field.name {
        "slot.layout" => match root.map(|root| root.layout) {
            Some(Ok(layout)) => FieldState::Read(Value::U32(layout.mask)),
            Some(Err(why)) => FieldState::Unreadable(why),
            None => FieldState::Unseen,
        },
        "stream.selection" => streams::project(root.map(|root| root.stream), VERTEX_STREAM),
        "slot.sampler_constants" => {
            let copy = root.and_then(|root| COPIES[CopyKind::Resource as usize].latest(root.epoch));
            FieldState::Unreadable(copy.map_or(RESOURCE_COPY_GAP, |_| SUBMITTED_ORDER))
        }
        _ => {
            let reason = root.map_or(MATERIAL_COPY_GAP, |root| match root.layout {
                Ok(layout) => material_gap(
                    layout.material,
                    COPIES[CopyKind::Material as usize].latest(root.epoch),
                ),
                Err(why) => why,
            });
            FieldState::Unreadable(reason)
        }
    }
}

fn material_gap(block: Result<MaterialBlock, TraceId>, copy: Option<CopyCall>) -> TraceId {
    match block {
        Err(why) => why,
        Ok(block) => {
            // The latest observation can diagnose missing capture but
            // cannot select the reaching copy. Do not dereference staging
            // at seal, since TRACE-5A leaves arena reuse open.
            if copy.and_then(|copy| copy.staging_window(block)).is_some() {
                SUBMITTED_ORDER
            } else {
                MATERIAL_COPY_GAP
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forwards_resource_and_constant_calls_once() {
        let targets = [
            (0xa00d70, CopyKind::Resource),
            (0xa047e3, CopyKind::Constants),
        ];
        for (ret, kind) in targets {
            assert_eq!(copy_kind(COPY_WRAPPER, ret, 0), None);
            assert_eq!(copy_kind(COPY_BODY, FORWARD_RETURN, ret), Some(kind));
        }
        assert_eq!(copy_kind(COPY_BODY, FORWARD_RETURN, 0xa00d75), None);
        assert_eq!(
            copy_kind(MATERIAL_COPY, 0xaac8e2, 0),
            Some(CopyKind::Material)
        );
        assert_eq!(copy_kind(COPY_BODY, 0xaad2c2, 0), Some(CopyKind::Material));
        assert_eq!(copy_kind(MATERIAL_COPY, 0xaad2c2, 0), None);
    }

    #[test]
    fn two_copies_to_the_same_destination_keep_separate_receipts() {
        let log = CopyLog::<2>::new();
        let first = CopyCall::new(7, 0x1000, 0x4000, 0xb4).unwrap();
        let second = CopyCall::new(7, 0x2000, 0x4000, 0xb4).unwrap();
        assert_eq!(first.bytes, 0x2d0);
        assert_eq!(log.record(1, first), Ok(()));
        assert_eq!(log.record(1, second), Ok(()));
        assert_eq!(log.receipt((1 << 32) | 1), Some(first));
        assert_eq!(log.receipt((1 << 32) | 2), Some(second));
        assert_eq!(log.record(1, first), Err(Loss::Full));
        assert_eq!(log.latest(1), Some(second));
        assert_eq!(log.latest(2), None);
        let block = material_block(0x4020, 32, 1);
        assert_eq!(material_gap(block, log.latest(1)), SUBMITTED_ORDER);
    }

    #[test]
    fn receipt_capacity_restarts_next_epoch_without_aliasing() {
        let log = CopyLog::<1>::new();
        let receipt = CopyCall::new(7, 0x1000, 0x4000, 0xb4).unwrap();
        assert!(log.record(1, receipt).is_ok());
        assert!(log.record(2, receipt).is_ok());
        assert_eq!(log.record(1, receipt), Err(Loss::Generation));
        assert_eq!(log.receipt((1 << 32) | 1), None);
        assert_eq!(log.receipt((2 << 32) | 1), Some(receipt));
    }

    #[test]
    fn reused_arena_keeps_both_receipts_but_cannot_prove_bytes() {
        let log = CopyLog::<2>::new();
        let first = CopyCall::new(7, 0x1000, 0x4000, 0x20).unwrap();
        let reused = CopyCall::new(8, 0x1000, 0x8000, 0x20).unwrap();
        assert!(log.record(3, first).is_ok());
        assert!(log.record(3, reused).is_ok());
        assert_eq!(log.receipt((3 << 32) | 1), Some(first));
        assert_eq!(log.receipt((3 << 32) | 2), Some(reused));
        let block = material_block(0x4020, 32, 1);
        assert_eq!(material_gap(block, log.latest(3)), MATERIAL_COPY_GAP);
        assert_eq!(
            material_gap(block, log.receipt((3 << 32) | 1)),
            SUBMITTED_ORDER
        );
    }

    #[test]
    fn material_range_excludes_neighboring_blocks() {
        let copy = CopyCall::new(7, 0x1000, 0x4000, MATERIAL_POOL_BYTES / 4).unwrap();
        let before = material_block(0x4000, 32, 1).unwrap();
        let selected = material_block(0x4020, 48, 1).unwrap();
        let after = material_block(0x4050, 32, 1).unwrap();
        assert_eq!(copy.staging_window(before), Some(0x1000..0x1020));
        assert_eq!(copy.staging_window(selected), Some(0x1020..0x1050));
        assert_eq!(copy.staging_window(after), Some(0x1050..0x1070));
        let outside =
            material_block(0x4000 + u64::from(MATERIAL_POOL_BYTES) - 0x10, 32, 1).unwrap();
        assert_eq!(copy.staging_window(outside), None);
    }

    #[test]
    fn unaligned_prefix_leaves_the_late_reload_descriptor_unreadable() {
        let copy = CopyCall::new(7, 0x1000, 0x4000, MATERIAL_POOL_BYTES / 4).unwrap();
        let unaligned = material_block(0x4020, 32 + 13, 1);
        assert_eq!(material_gap(unaligned, Some(copy)), DESCRIPTOR_OFFSET);
        let aligned = material_block(0x4020, 32 + 16, 1);
        // Even an aligned live material does not establish whether its
        // latest reload was included in the copy that reached this draw.
        assert_eq!(material_gap(aligned, Some(copy)), SUBMITTED_ORDER);
    }

    #[test]
    fn rejects_invalid_copy_extents() {
        assert!(CopyCall::new(7, 0x1000, 0x4000, 0).is_none());
        assert!(CopyCall::new(7, 0x1000, u64::MAX - 3, 1).is_none());
        assert!(CopyCall::new(7, u64::MAX - 3, 0x4000, 1).is_none());
    }

    #[test]
    fn usual_and_extended_slot_offsets() {
        assert_eq!(slot_offset(0x15b, 0), Some(0));
        assert_eq!(slot_offset(0x15b, 2), None);
        assert_eq!(slot_offset(0x15b, 6), Some(0x20));
        assert_eq!(slot_offset(0x15b, 8), Some(0x28));
        assert_eq!(slot_offset(0x1db, 8), Some(0x30));
        assert_eq!(slot_offset(0x14b, 4), None);
        assert_eq!(slot_offset(0x14b, 8), Some(0x20));
    }

    #[test]
    fn root_layout_requires_the_static_shape_and_stream_pointer() {
        assert_eq!(
            validate_layout(0x15b, |offset| (offset == 0).then_some(0x1000)),
            Ok(0x15b)
        );
        assert_eq!(validate_layout(0x15b, |_| Some(0)), Err(ROOT_ZERO));
        assert_eq!(validate_layout(0x15b, |_| None), Err(ROOT_ZERO));
        assert_eq!(
            validate_layout(0x15f, |_| panic!("neighboring layout")),
            Err(ROOT_MASK)
        );
    }

    // ---- row draws: the root call returning to 0xab586f
    const IMAGE: u64 = 0x1_4000_0000;
    const FRAME: u64 = 0x7000_1000;
    const OWNER: u64 = 0x5000;
    const ENCODER: u64 = 0x6000;
    const ROW: u64 = 0x8000;
    const PART: u64 = 0x9000;
    const MATERIAL: u64 = 0xb000;

    struct Stack(std::collections::HashMap<u64, u64>);

    impl Stack {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
            let word = self.0.get(&address)?.to_le_bytes();
            let len = bytes.len();
            (len <= 8).then(|| bytes.copy_from_slice(&word[..len]))
        }
    }

    fn row_stack(spot_return: u64, slot: u64) -> Stack {
        let mut words = std::collections::HashMap::new();
        words.insert(FRAME + 8, IMAGE + spot_return);
        words.insert(FRAME - 0x730, slot);
        words.insert(FRAME - 0x718, OWNER);
        words.insert(OWNER, ENCODER);
        words.insert(ROW + 8, PART);
        words.insert(PART, 0xa000);
        words.insert(0xa000 + 0x20, MATERIAL);
        words.insert(MATERIAL + 0x3f4, 0x15b);
        Stack(words)
    }

    fn row_regs() -> RowRegs {
        RowRegs { frame: FRAME, owner: OWNER, encoder: ENCODER, root: 0xc000, part: PART, row: ROW, material: MATERIAL, mask: 0x15b }
    }

    fn join(stack: &Stack, regs: RowRegs) -> Result<RowJoin, TraceId> {
        row_join(IMAGE, regs, &mut |a: u64, b: &mut [u8]| stack.read(a, b))
    }

    #[test]
    fn a_row_draw_through_0xab586f_is_accepted_with_a_proven_frame() {
        for (spot_return, slot) in [(0xa1302a, 0), (0xa13041, 1), (0xa13084, 3)] {
            let stack = row_stack(spot_return, slot);
            assert_eq!(
                join(&stack, row_regs()),
                Ok(RowJoin { slot: slot as u8, material: MATERIAL, mask: 0x15b }),
                "return {spot_return:#x}"
            );
        }
    }

    #[test]
    fn a_row_draw_through_0xab586f_with_an_unproven_frame_is_refused() {
        // Not a Spot return, a slot that does not agree, a different owner, encoder or part, a row that
        // names another part, and unreadable words each leave the frame unproven.
        let wrong_return = row_stack(0xa13050, 1);
        assert_eq!(join(&wrong_return, row_regs()), Err(ROOT_FRAME));
        let wrong_slot = row_stack(0xa13041, 3);
        assert_eq!(join(&wrong_slot, row_regs()), Err(ROOT_FRAME));
        let good = row_stack(0xa13041, 1);
        for regs in [
            RowRegs { owner: OWNER + 8, ..row_regs() },
            RowRegs { encoder: ENCODER + 8, ..row_regs() },
            RowRegs { part: PART + 8, ..row_regs() },
            RowRegs { frame: FRAME + 16, ..row_regs() },
            RowRegs { frame: 0, ..row_regs() },
            RowRegs { owner: 0, ..row_regs() },
            RowRegs { material: MATERIAL + 8, ..row_regs() },
            RowRegs { mask: 0x15f, ..row_regs() },
        ] {
            assert_eq!(join(&good, regs), Err(ROOT_FRAME), "{regs:?}");
        }
        let mut unreadable = row_stack(0xa13041, 1);
        unreadable.0.remove(&(MATERIAL + 0x3f4));
        assert_eq!(join(&unreadable, row_regs()), Err(ROOT_FRAME));
        let mut no_material = row_stack(0xa13041, 1);
        no_material.0.insert(0xa000 + 0x20, 0);
        assert_eq!(join(&no_material, row_regs()), Err(ROOT_FRAME));
    }

    // ---- the row root call's record (draft 7B-ROWSTREAM tests 12 to 14)

    const PRODUCER: u64 = 0x7777;
    const TABLE_ADDR: u64 = 0x30_0000;
    const RENDERER: u64 = 0x60_0000;

    struct Ranges(std::collections::HashMap<u64, Vec<u8>>);

    impl Ranges {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
            let (start, data) = self.0.iter().map(|(start, data)| (*start, data)).find(|(start, data)| {
                address >= *start && address + bytes.len() as u64 <= *start + data.len() as u64
            })?;
            let at = (address - start) as usize;
            bytes.copy_from_slice(&data[at..at + bytes.len()]);
            Some(())
        }
    }

    /// The row's root array at RSI (`root[0] = P`), P's 176 bytes, and the owner C with `u64[C+0xb0] = ctx`.
    fn row_ranges(p: u64, ctx: u64) -> Ranges {
        let mut ranges = std::collections::HashMap::new();
        let mut root = vec![0u8; 0x40];
        root[..8].copy_from_slice(&p.to_le_bytes());
        ranges.insert(0xc000, root);
        ranges.insert(p, vec![0u8; streams::TABLE_BYTES]);
        let mut owner = vec![0u8; 0xc0];
        owner[0xb0..0xb8].copy_from_slice(&ctx.to_le_bytes());
        ranges.insert(OWNER, owner);
        Ranges(ranges)
    }

    fn row_join_ok() -> Result<RowJoin, TraceId> {
        join(&row_stack(0xa13041, 1), row_regs())
    }

    struct Stores {
        last: streams::RowLast<8>,
        kept: streams::Kept<8>,
        lives: streams::Lives<8>,
    }

    impl Stores {
        fn new() -> Self {
            Self { last: streams::RowLast::new(), kept: streams::Kept::new(), lives: streams::Lives::new() }
        }

        fn root(&self, ranges: &Ranges, call: Option<streams::RowCall>) {
            streams::row_root_with(
                &self.last, &self.kept, &self.lives, 9, 3, Some(PRODUCER), call,
                &mut |a: u64, b: &mut [u8]| ranges.read(a, b), RENDERER, || {},
            );
        }
    }

    // (12) an armed row root call writes E, slot, R, part (and C) from the row's registers and its proven join
    #[test]
    fn an_armed_row_root_call_writes_the_key_from_the_row_regs() {
        let _serial = streams::serial();
        let stores = Stores::new();
        let ranges = row_ranges(TABLE_ADDR, TABLE_ADDR);
        let call = row_call(row_regs(), &row_join_ok()).expect("a proven frame gives a call");
        assert_eq!(
            call.key,
            streams::RowKey { encoder: ENCODER, owner: OWNER, slot: 1, row: ROW, part: PART }
        );
        assert_eq!((call.root, call.mask), (0xc000, 0x15b));
        // Each Spot return passes its own slot.
        for (spot_return, slot) in [(0xa1302a, 0), (0xa13041, 1), (0xa13084, 3)] {
            let join = join(&row_stack(spot_return, slot), row_regs());
            assert_eq!(row_call(row_regs(), &join).map(|call| call.key.slot), Some(slot));
        }
        stores.root(&ranges, Some(call));
        let (state, _, key, table) = stores.last.peek(PRODUCER).expect("a record");
        assert_eq!(state, streams::RowState::Fresh);
        assert_eq!(key, call.key);
        assert_eq!(table, TABLE_ADDR);
        // A frame that was not proven gives no call, and the record of this producer is invalidated.
        let unproven = join(&row_stack(0xa13050, 1), row_regs());
        assert_eq!(unproven, Err(ROOT_FRAME));
        assert!(row_call(row_regs(), &unproven).is_none());
        stores.root(&ranges, row_call(row_regs(), &unproven));
        assert_eq!(stores.last.peek(PRODUCER).map(|peek| peek.0), Some(streams::RowState::Consumed));
    }

    // (13) RSI[0] != C+0xb0
    #[test]
    fn a_root_word_that_is_not_the_owner_table_word_is_row_table_differs() {
        let _serial = streams::serial();
        let call = row_call(row_regs(), &row_join_ok()).expect("call");
        let same = Stores::new();
        same.root(&row_ranges(TABLE_ADDR, TABLE_ADDR), Some(call));
        assert_ne!(same.last.peek(PRODUCER).map(|peek| peek.1), Some(streams::Verdict::RowTableDiffers));
        let stores = Stores::new();
        stores.root(&row_ranges(TABLE_ADDR, TABLE_ADDR + 0x1000), Some(call));
        let (state, verdict, _, table) = stores.last.peek(PRODUCER).expect("a record");
        assert_eq!((state, verdict, table), (streams::RowState::Fresh, streams::Verdict::RowTableDiffers, TABLE_ADDR));
    }

    // (14) off and unarmed: the gate loads and no reads
    #[test]
    fn off_costs_one_load_unarmed_two_and_neither_reads() {
        let _serial = streams::serial();
        // (The stamp epoch it reads is written by the tests that hold the engine MEM lock for a body.)
        let _body = crate::mem::test_state::MEM_BODY.lock();
        let reads = std::cell::Cell::new(0u32);
        let producers = std::cell::Cell::new(0u32);
        let calls = std::cell::Cell::new(0u32);
        let attempt = |epoch: u64| {
            let before = streams::gate_loads();
            streams::row_root(
                epoch,
                || {
                    producers.set(producers.get() + 1);
                    Some(PRODUCER)
                },
                || {
                    calls.set(calls.get() + 1);
                    None
                },
                &mut |_: u64, _: &mut [u8]| {
                    reads.set(reads.get() + 1);
                    None
                },
                RENDERER,
            );
            streams::gate_loads() - before
        };
        let untouched = || (reads.get(), producers.get(), calls.get(), streams::row_peek(PRODUCER));
        // Switch off: exactly one relaxed load, whatever the epoch.
        streams::set_switch(false);
        streams::arm(9);
        assert_eq!(attempt(9), 1);
        assert_eq!(attempt(0), 1);
        assert_eq!(untouched(), (0, 0, 0, None));
        // Switch on, readers unarmed: two (the switch and the tag). With no epoch at all, the switch only.
        streams::set_switch(true);
        streams::arm(0);
        assert_eq!(attempt(9), 2);
        assert_eq!(attempt(0), 1);
        streams::arm(8);
        assert_eq!(attempt(9), 2);
        assert_eq!(untouched(), (0, 0, 0, None));
        // Armed: the gate opens, the producer and the call are asked for, and the record is invalidated or
        // written only then.
        streams::arm(9);
        assert_eq!(attempt(9), 2);
        assert_eq!((producers.get(), calls.get()), (1, 1));
        streams::set_switch(false);
        streams::arm(11);
    }
}
