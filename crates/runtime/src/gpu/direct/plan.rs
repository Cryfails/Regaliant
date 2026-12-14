//! Pure lowering of a saved stage recipe to the facts the C2-W consumer reads.
//!
//! No lock, no lookup, no game state. It runs once per handle at store load. Every value comes
//! from the recipe rows, the stage's `Spec` and the saved write bits; nothing is inferred. A
//! recipe this module cannot represent exactly refuses as `program_interface`.

use super::bindings::{Descriptor, MAX_PTRS, MAX_READS, ResourceKind, SgprBlock, ResourceWriteBits, SgprWord, Word, read_count};
use super::super::readers::PacketHeader;
use super::part::{GS_USER_DATA, Refusal};
use super::store::kinds::{self, StoreKinds};
use super::store::recipe::{self, RecipeOp, RecipeRow};
use rdna::translate::{self as tr, Spec};

const NONE: u32 = u32::MAX;

// The recipe's own constants (store/recipe.rs, private there): resource kinds, the written bit
// and the output binding kinds.
const BUFFER: u16 = 0;
const IMAGE: u16 = 1;
const SAMPLER: u16 = 2;
const GLOBAL: u16 = 3;
const WRITTEN: u16 = 1 << 4;
const STORAGE_BUFFER: u16 = 0;
const SAMPLED_IMAGE: u16 = 1;
const IMAGE_ALT: u16 = 2;
const SAMPLE: u16 = 5;
const COMPARE_SAMPLE: u16 = 6;

fn word_count(kind: u16) -> u32 {
    match kind {
        BUFFER | SAMPLER => 4,
        IMAGE => 8,
        GLOBAL => 2,
        _ => 0,
    }
}

fn refuse<T>() -> Result<T, Refusal> {
    Err(Refusal::ProgramInterface)
}

/// A 64-bit pointer the recipe reads through.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum PtrRef {
    /// User words k and k + 1.
    UserPtr(u8),
    /// The program's code base plus this byte offset (`Ptr::Pc`).
    Pc(u64),
    /// A 64-bit read `byte` bytes past the pointer `parent`, an index into `LoweredStage::pointers`.
    Mem(u32, u32),
}

/// Where one dword of the SGPR block, or of a descriptor, comes from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum Src {
    /// User data word k.
    User(u8),
    /// The dword at `byte` bytes past the pointer.
    Load { ptr: PtrRef, byte: u32 },
    /// The program's code address, low or high dword.
    CodeBase { high: bool },
    /// Dword of the resource's info block, filled by the resolver.
    Info { resource: u16, dword: u8 },
    Const(u32),
    /// Low or high dword of the pointer plus the bias.
    PtrLo(PtrRef, u32),
    PtrHi(PtrRef, u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct SrcWord {
    pub dst: u16,
    pub src: Src,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum Kind {
    Buffer,
    Image,
    Sampler { compare: bool },
}

impl Kind {
    pub(in crate::gpu::native_pass) fn read_kind(self) -> ResourceKind {
        match self {
            Self::Buffer => ResourceKind::Buffer,
            Self::Image => ResourceKind::Image,
            Self::Sampler { compare } => ResourceKind::Sampler { compare },
        }
    }
}

/// One Binding row: a descriptor of the stage.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct LoweredResource {
    pub kind: Kind,
    /// The recipe's resource index (the translator's plan order).
    pub resource: u16,
    /// The descriptor slot.
    pub binding: u32,
    pub info_dst: u16,
    pub written: bool,
    /// Some(false) is Buffer, Some(true) is Global.
    pub global: Option<bool>,
    /// The descriptor words of the resource (4, 8 or 2).
    pub words: Box<[Src]>,
    /// The same words as the evaluator's sources.
    pub descriptor: Box<[Word]>,
}

/// How a stage reaches its SGPR block (`Spec::sgpr_pc`, `Spec::sgpr_ubo`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum SgprIface {
    /// A storage block over the whole ring, read from a base the stage's push constant gives: `pc` is
    /// the byte offset in the push constant range, 0 for the vertex stage and 4 for the pixel stage.
    Push { pc: u8 },
    /// A uniform block (std140, `uvec4 data[]`) of its own range, bound at the stage's slot. No push constant.
    Uniform,
}

impl SgprIface {
    pub(in crate::gpu::native_pass) fn name(self) -> &'static str {
        match self {
            Self::Push { .. } => "push",
            Self::Uniform => "uniform",
        }
    }

    pub(in crate::gpu::native_pass) fn is_uniform(self) -> bool {
        self == Self::Uniform
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct LoweredStage {
    pub code_hash: u64,
    pub dwords: u16,
    pub iface: SgprIface,
    pub sgpr_binding: u32,
    pub user_count: u8,
    /// User words that descriptors and scalar loads depend on (Stage row `b`).
    pub user_mask: u32,
    /// Every SGPR dword the block fills, by dst, ascending. Others are zero.
    pub words: Box<[SrcWord]>,
    /// The pointers the words and resources read through, in recipe order.
    pub pointers: Box<[PtrRef]>,
    pub resources: Box<[LoweredResource]>,
    /// The SGPR descriptor and one per Binding row.
    pub descriptors: u16,
    /// Bit n: the stage may write through descriptor slot n (the SGPR block's binding is engine
    /// memory and adds none). None when what it may write is unknown: a written resource with a
    /// slot of 64 or more or no Binding row, or a store that goes through no binding whose written
    /// bit is set (a VGPR-address global, flat, scratch, SMEM or GDS store), or a store record that
    /// is missing, of another classifier version or not proven. The caller must treat None as
    /// unknown, never as "writes nothing".
    pub write_slots: Option<u64>,
    /// `write_slots` for the bound resources alone: bit n for each written resource bound at slot n,
    /// whatever else the stage stores to. 7B's write bits (`PairWrites`), which carry the address
    /// store flag beside them. None as `write_slots` is for an unplaceable resource.
    pub bound_slots: Option<u64>,
    /// The user word the translation overwrites with the draw's start instance (`gl_BaseInstance`,
    /// `Spec::base_instance_sgpr`), when it is one of the stage's user words.
    pub base_instance: Option<u8>,
    /// What the stage's program stores to, from its closing Stores row. None: no such row, or one
    /// made by another classifier version. Unknown is never safe.
    pub stores: Option<StoreKinds>,
    /// `words` as the evaluator's sources, without the resolver's `Info` words.
    pub sgpr_words: Box<[SgprWord]>,
    /// Guest reads one evaluation makes: the pointer chain and the grouped loads.
    pub reads: u16,
}

/// Dwords of one uniform block slot: std140 `uvec4`, so a uniform block's range is a multiple of 16 bytes.
const UBO_QUAD_DWORDS: usize = 4;

impl LoweredStage {
    /// The bytes of the stage's block, rounded up to 16: the range of a uniform block's descriptor.
    pub(in crate::gpu::native_pass) fn block_range(&self) -> u32 {
        (u32::from(self.dwords) * 4).next_multiple_of(16)
    }

    /// Words the stage's block takes in the part's SGPR scratch. A uniform block takes whole
    /// `uvec4`s, so its range ends inside the ring; a storage block takes its dwords.
    pub(in crate::gpu::native_pass) fn block_words(&self) -> usize {
        match self.iface {
            SgprIface::Uniform => usize::from(self.dwords).next_multiple_of(UBO_QUAD_DWORDS),
            SgprIface::Push { .. } => usize::from(self.dwords),
        }
    }

    /// Where the stage's block starts in the scratch when `len` words are already there: a uniform
    /// block starts on a multiple of `ubo_align` bytes (the ring's base is one too), a storage block
    /// right after them.
    pub(in crate::gpu::native_pass) fn block_start(&self, len: usize, ubo_align: u32) -> usize {
        match self.iface {
            SgprIface::Uniform => len.next_multiple_of((ubo_align as usize / 4).max(UBO_QUAD_DWORDS)),
            SgprIface::Push { .. } => len,
        }
    }

    /// The stage's SGPR descriptor when its block starts `start` words into the part's block.
    pub(in crate::gpu::native_pass) fn sgpr_descriptor(&self, start: u32) -> Descriptor {
        let block = match self.iface {
            SgprIface::Uniform => SgprBlock { uniform: true, offset: start * 4, range: self.block_range() },
            SgprIface::Push { .. } => SgprBlock::STORAGE,
        };
        Descriptor::Sgpr(self.sgpr_binding, block)
    }

    /// The dword the program's code base (low half) is stored at.
    pub(in crate::gpu::native_pass) fn code_base(&self) -> Option<u16> {
        self.words.iter().find(|word| word.src == Src::CodeBase { high: false }).map(|word| word.dst)
    }

    /// The load row of the stage's SGPR layout: `A7 STORE_LOWERED_SGPR`. `range` is the block's own
    /// bytes rounded to 16 (a uniform descriptor's range).
    pub(in crate::gpu::native_pass) fn layout_row(&self, program: u64, stage: &str) -> String {
        format!("A7 STORE_LOWERED_SGPR prog={program:016x} stage={stage} iface={} binding={} dwords={} range={} code_base={} users={}",
            self.iface.name(), self.sgpr_binding, self.dwords, self.block_range(),
            self.code_base().map_or(-1, i32::from), self.user_count)
    }
}

/// The stage order of the 7B draw facts (`reach.rs` `STAGES`). P3a lowers the vertex and pixel
/// stages only: entries 2 to 5 of `PairWrites::write_bits` are always 0.
pub(in crate::gpu::native_pass) const WRITE_STAGES: usize = 6;
pub(in crate::gpu::native_pass) const WRITE_STAGE_VERTEX: usize = 0;
pub(in crate::gpu::native_pass) const WRITE_STAGE_PIXEL: usize = 1;

/// One pair's shader write facts in 7B's shape, made once at store load. Copy, no heap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct PairWrites {
    /// Bit n of entry s: stage s may write through binding slot n. Entries 2 to 5 are always 0.
    pub write_bits: [u64; WRITE_STAGES],
    /// Per stage, [vertex, pixel]: the store record proves no store outside a set bit. A stage
    /// that is not there (no pixel stage) writes nothing and counts as proven.
    pub no_address_stores: [bool; 2],
}

impl PairWrites {
    /// 7B's draw flag: every stage proves it.
    pub fn draw_no_address_stores(&self) -> bool {
        self.no_address_stores == [true; 2]
    }
}

/// The write facts of a lowered pair. None when either stage's write slots are unknown: a written
/// resource with no binding or a slot past the 64 bits.
fn pair_writes(vertex: &LoweredStage, pixel: Option<&LoweredStage>) -> Option<PairWrites> {
    let proven = |stage: &LoweredStage| stage.stores.is_some_and(StoreKinds::no_address_stores);
    let mut writes = PairWrites { write_bits: [0; WRITE_STAGES], no_address_stores: [proven(vertex), true] };
    writes.write_bits[WRITE_STAGE_VERTEX] = vertex.bound_slots?;
    if let Some(pixel) = pixel {
        writes.write_bits[WRITE_STAGE_PIXEL] = pixel.bound_slots?;
        writes.no_address_stores[WRITE_STAGE_PIXEL] = proven(pixel);
    }
    Some(writes)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct Lowered {
    pub vertex: LoweredStage,
    /// With the pair's saved PS 0x203 word.
    pub pixel: Option<(LoweredStage, u32)>,
    /// Any resource of either stage is written, or either stage may store through no binding or
    /// has no store record that proves it does not (`c2:stage_writes`).
    pub writes_resource: bool,
    /// The pair's write facts for 7B. None: a stage's bound write slots are unknown.
    pub writes: Option<PairWrites>,
}

impl Lowered {
    /// The six 7B masks for the issued VS and optional PS. Other stages are
    /// excluded by the caller's sealed stage proof.
    pub fn binding_write_masks(&self) -> Option<[u64; WRITE_STAGES]> {
        let mut masks = [0; WRITE_STAGES];
        masks[WRITE_STAGE_VERTEX] = self.vertex.bound_slots?;
        if let Some((pixel, _)) = &self.pixel {
            masks[WRITE_STAGE_PIXEL] = pixel.bound_slots?;
        }
        Some(masks)
    }

    /// Unlike no_address_stores, this also excludes buffer and image stores.
    pub fn scans_prove_no_memory_stores(&self) -> bool {
        let proven = |stage: &LoweredStage| stage.stores.is_some_and(|stores| !stores.any_store());
        proven(&self.vertex) && self.pixel.as_ref().is_none_or(|(pixel, _)| proven(pixel))
    }
}

/// What the seal's walk keeps of a stage's root guard (`packet.rs` `Guard`): `Consumed` only when
/// the stage is enabled and its user data holds the root pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum RootGuard { Consumed, NotConsumed, Stale }

/// The sealed walk's root (`packet.rs` `Root`): the two address words the root setter copied, and the
/// guard of each stage, `[vertex, pixel]`. C2-W builds it from `Read<Root>`; None for a root that
/// was not read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct RootRecord {
    pub words: [u32; 2],
    pub guards: [RootGuard; 2],
}

/// A stage's header as the seal read it (`Read<Option<PacketHeader>>`): a failed read, no stage, or
/// the header. A `Result<Option<PacketHeader>, E>` converts with `into`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) enum StageHeader { Unread, Absent, Header(PacketHeader) }

impl<E> From<Result<Option<PacketHeader>, E>> for StageHeader {
    fn from(read: Result<Option<PacketHeader>, E>) -> Self {
        match read {
            Ok(Some(header)) => Self::Header(header),
            Ok(None) => Self::Absent,
            Err(_) => Self::Unread,
        }
    }
}

/// The saved facts of one stage.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct StageInput<'a> {
    pub rows: &'a [RecipeRow],
    pub spec: &'a Spec,
    pub write_bits: Option<&'a [ResourceWriteBits]>,
    pub code_hash: u64,
}

struct Pending {
    kind: u16,
    info_dst: u32,
    words: Vec<Src>,
}

fn kind_of(flags: u16, resource: u16) -> Option<Kind> {
    Some(match (flags, resource) {
        (STORAGE_BUFFER, BUFFER | GLOBAL) => Kind::Buffer,
        (SAMPLED_IMAGE | IMAGE_ALT, IMAGE) => Kind::Image,
        (SAMPLE, SAMPLER) => Kind::Sampler { compare: false },
        (COMPARE_SAMPLE, SAMPLER) => Kind::Sampler { compare: true },
        // Storage images and per-mip views have no `ResourceKind`.
        _ => return None,
    })
}

/// Lower one stage's rows. Everything the draw's descriptor and SGPR layout needs that the
/// recipe cannot give exactly refuses as `program_interface`:
/// a `dep_loads` translation, a uniform SGPR block the head row does not mark or one with a push
/// constant, a storage block with no push constant offset, a storage image or per-mip binding, a
/// descriptor count other than one, and a recipe that disagrees with its spec or write bits.
pub(in crate::gpu::native_pass) fn lower_stage(
    rows: &[RecipeRow], spec: &Spec, write_bits: Option<&[ResourceWriteBits]>, code_hash: u64,
) -> Result<LoweredStage, Refusal> {
    use RecipeOp::*;
    // The shader shifts its user words by a value read at run time.
    if spec.dep_loads { return refuse(); }
    let [head, sgpr, rest @ ..] = rows else { return refuse() };
    // The closing Stores row is not a body row. A stage without one lowers with unknown stores.
    let (rest, stores) = match rest.split_last() {
        Some((tail, body)) if tail.op == Stores => (body, recipe::stores(std::slice::from_ref(tail)).map(|(kinds, _)| kinds)),
        _ => (rest, None),
    };
    let write_bits = write_bits.ok_or(Refusal::ProgramInterface)?;
    let user_count = head.a >> 16;
    if head.op != Stage || sgpr.op != Sgpr
        || user_count != u32::from(spec.user_sgprs) || user_count > tr::SGPR_DATA_USER
        || head.c > u32::from(u16::MAX)
    {
        return refuse();
    }
    // A storage block needs the stage's own push constant offset (`prepare_run`). A uniform block has
    // none, and the head row says the translator chose it (`sgpr_ubo` bit 0, the stage flags >> 8).
    let iface = match (sgpr.flags, sgpr.b) {
        (0, pc) if pc != NONE && pc == tr::sgpr_pc_offset(spec.stage) => SgprIface::Push { pc: pc as u8 },
        (1, NONE) if matches!(head.flags >> 8, 1 | 3) => SgprIface::Uniform,
        _ => return refuse(),
    };
    let dwords = head.c as usize;
    let mut taken = vec![false; dwords];
    let mut words: Vec<SrcWord> = Vec::new();
    let mut put = |dst: u32, src: Src| -> Result<(), Refusal> {
        let at = usize::try_from(dst).ok().filter(|&at| at < dwords && !taken[at]).ok_or(Refusal::ProgramInterface)?;
        taken[at] = true;
        words.push(SrcWord { dst: dst as u16, src });
        Ok(())
    };
    for k in 0..user_count {
        put(k, Src::User(k as u8))?;
    }

    let mut pointers: Vec<PtrRef> = Vec::new();
    // The pointer ordinal of each pointer row.
    let mut ordinal: Vec<Option<u32>> = vec![None; rows.len()];
    let mut resources: Vec<Pending> = Vec::new();
    let mut outputs: Vec<LoweredResource> = Vec::new();
    let mut remaining = 0;
    let mut bindings_started = false;
    for (i, row) in rest.iter().enumerate() {
        let index = i + 2;
        let RecipeRow { op, flags, a, b, c } = *row;
        let pointer = |row: u32| ordinal.get(row as usize).copied().flatten().ok_or(Refusal::ProgramInterface);
        if bindings_started && op != Binding { return refuse(); }
        match op {
            UserPointer if flags == 0 && b == 0 && c == 0 => {
                if a.checked_add(2).is_none_or(|end| end > user_count) { return refuse(); }
                ordinal[index] = Some(intern(&mut pointers, PtrRef::UserPtr(a as u8)));
            }
            PcPointer if flags == 0 && c == 0 => {
                ordinal[index] = Some(intern(&mut pointers, PtrRef::Pc(u64::from(a) | u64::from(b) << 32)));
            }
            MemoryPointer if flags == 0 && c == 0 => {
                let parent = pointer(a)?;
                ordinal[index] = Some(intern(&mut pointers, PtrRef::Mem(parent, b)));
            }
            Load if resources.is_empty() && flags <= 1 => {
                let ptr = pointers[pointer(a)? as usize];
                let (dst, width) = (c & 0xffff, c >> 16);
                if !matches!(width, 1 | 2 | 4 | 8 | 16) { return refuse(); }
                for dword in 0..width {
                    let byte = dword.checked_mul(4).and_then(|add| b.checked_add(add)).ok_or(Refusal::ProgramInterface)?;
                    put(dst.saturating_add(dword), Src::Load { ptr, byte })?;
                }
            }
            Resource if remaining == 0 && flags & !0x3f3 == 0 && a as usize == resources.len() => {
                let kind = flags & 3;
                let bits = write_bits.get(resources.len()).ok_or(Refusal::ProgramInterface)?;
                let global = match kind { BUFFER => Some(false), GLOBAL => Some(true), _ => None };
                if (bits.written, bits.global) != (flags & WRITTEN != 0, global) { return refuse(); }
                if u16::try_from(resources.len()).is_err() { return refuse(); }
                remaining = word_count(kind);
                resources.push(Pending { kind, info_dst: b, words: Vec::new() });
            }
            UserWord | Constant | MemoryWord | PointerLow | PointerHigh
                if flags == 0 && c == 0 && remaining != 0 =>
            {
                let src = match op {
                    UserWord if b == 0 && a < user_count => Src::User(a as u8),
                    Constant if b == 0 => Src::Const(a),
                    MemoryWord => Src::Load { ptr: pointers[pointer(a)? as usize], byte: b },
                    PointerLow => Src::PtrLo(pointers[pointer(a)? as usize], b),
                    PointerHigh => Src::PtrHi(pointers[pointer(a)? as usize], b),
                    _ => return refuse(),
                };
                resources.last_mut().ok_or(Refusal::ProgramInterface)?.words.push(src);
                remaining -= 1;
            }
            Binding if remaining == 0 => {
                bindings_started = true;
                let resource = resources.get(b as usize).ok_or(Refusal::ProgramInterface)?;
                let kind = kind_of(flags, resource.kind).ok_or(Refusal::ProgramInterface)?;
                // The draw's sink writes one descriptor per item.
                if c != 1 { return refuse(); }
                let bits = write_bits[b as usize];
                let descriptor = resource.words.iter().map(|&src| extended_word(src, &pointers)).collect::<Option<Box<[Word]>>>()
                    .ok_or(Refusal::ProgramInterface)?;
                outputs.push(LoweredResource {
                    kind, resource: b as u16, binding: a,
                    info_dst: u16::try_from(resource.info_dst).map_err(|_| Refusal::ProgramInterface)?,
                    written: bits.written, global: bits.global, words: resource.words.clone().into(), descriptor,
                });
            }
            _ => return refuse(),
        }
    }
    if remaining != 0 || resources.len() != write_bits.len() { return refuse(); }
    for (r, resource) in resources.iter().enumerate() {
        for dword in 0..tr::RES_INFO_DWORDS {
            put(resource.info_dst.saturating_add(dword), Src::Info { resource: r as u16, dword: dword as u8 })?;
        }
    }
    put(sgpr.c, Src::CodeBase { high: false })?;
    put(sgpr.c.saturating_add(1), Src::CodeBase { high: true })?;
    words.sort_by_key(|word| word.dst);
    let bound_slots = write_slots(&outputs, write_bits);
    // Only a stage whose record proves every store goes through a binding may name its slots.
    let write_slots = bound_slots.filter(|_| stores.is_some_and(StoreKinds::no_address_stores));
    // The evaluator's form of the block: the resolver's `Info` words are not its.
    let sgpr_words = words.iter()
        .filter(|word| !matches!(word.src, Src::Info { .. }))
        .map(|word| extended_word(word.src, &pointers).map(|src| SgprWord { dst: word.dst, src }))
        .collect::<Option<Box<[SgprWord]>>>().ok_or(Refusal::ProgramInterface)?;
    let reads = read_count(&pointers, &sgpr_words, outputs.iter().map(|output| &*output.descriptor));
    if pointers.len() > MAX_PTRS || reads > MAX_READS { return refuse(); }
    let base_instance = spec.base_instance_sgpr
        .and_then(|sgpr| sgpr.checked_sub(spec.user_base))
        .filter(|&word| u32::from(word) < user_count)
        .map(|word| word as u8);
    Ok(LoweredStage {
        code_hash, dwords: head.c as u16, iface, sgpr_binding: sgpr.a,
        user_count: user_count as u8, user_mask: head.b, words: words.into(), pointers: pointers.into(),
        descriptors: u16::try_from(1 + outputs.len()).map_err(|_| Refusal::ProgramInterface)?,
        resources: outputs.into(),
        write_slots, bound_slots, base_instance, stores, sgpr_words, reads: reads as u16,
    })
}

/// The ordinal of `ptr` among the stage's pointers, adding it when it is new: one entry for each
/// distinct pointer, so an ordinal names exactly one chain.
fn intern(pointers: &mut Vec<PtrRef>, ptr: PtrRef) -> u32 {
    let at = pointers.iter().position(|&known| known == ptr).unwrap_or_else(|| {
        pointers.push(ptr);
        pointers.len() - 1
    });
    at as u32
}

/// A recipe source as the evaluator's source. `Info` is the resolver's and has none.
pub(in crate::gpu::native_pass) fn extended_word(src: Src, pointers: &[PtrRef]) -> Option<Word> {
    let ordinal = |ptr: PtrRef| pointers.iter().position(|&known| known == ptr).and_then(|at| u16::try_from(at).ok());
    Some(match src {
        Src::User(k) => Word::User(k),
        Src::Load { ptr, byte } => Word::Load { ptr: ordinal(ptr)?, byte },
        Src::CodeBase { high } => Word::CodeBase { high },
        Src::Const(value) => Word::Const(value),
        Src::PtrLo(ptr, bias) => Word::PtrLo { ptr: ordinal(ptr)?, bias },
        Src::PtrHi(ptr, bias) => Word::PtrHi { ptr: ordinal(ptr)?, bias },
        Src::Info { .. } => return None,
    })
}

/// The descriptor slots through which the stage may write: for each written resource, the slot of
/// each Binding row that names it.
fn write_slots(outputs: &[LoweredResource], write_bits: &[ResourceWriteBits]) -> Option<u64> {
    let mut slots = 0u64;
    for (index, bits) in write_bits.iter().enumerate() {
        if !bits.written { continue; }
        let mut bound = false;
        for output in outputs.iter().filter(|output| usize::from(output.resource) == index) {
            if output.binding >= 64 { return None; }
            slots |= 1 << output.binding;
            bound = true;
        }
        if !bound { return None; }
    }
    Some(slots)
}

/// Lower a pair. A refusal of either stage refuses the pair.
pub(in crate::gpu::native_pass) fn lower(
    vertex: StageInput<'_>, pixel: Option<(StageInput<'_>, u32)>,
) -> Result<Lowered, Refusal> {
    let stage = |input: StageInput<'_>| lower_stage(input.rows, input.spec, input.write_bits, input.code_hash);
    let written = |input: StageInput<'_>| input.write_bits.is_some_and(|bits| bits.iter().any(|bit| bit.written));
    let written_resource = written(vertex) || pixel.is_some_and(|(input, _)| written(input));
    let vertex = stage(vertex)?;
    let pixel = pixel.map(|(input, word)| stage(input).map(|stage| (stage, word))).transpose()?;
    // The pair has one pipeline layout, with a push constant range or without: the stages share an interface.
    if pixel.as_ref().is_some_and(|(stage, _)| stage.iface.is_uniform() != vertex.iface.is_uniform()) {
        return refuse();
    }
    // A store the recipe cannot place counts like a written resource: unknown is never "no write".
    let unproven = |stage: &LoweredStage| !stage.stores.is_some_and(StoreKinds::no_address_stores);
    let writes_resource = written_resource || unproven(&vertex) || pixel.as_ref().is_some_and(|(stage, _)| unproven(stage));
    let start = std::time::Instant::now();
    let writes = pair_writes(&vertex, pixel.as_ref().map(|(stage, _)| stage));
    PAIR_WRITES_COST.record(start.elapsed());
    Ok(Lowered { vertex, pixel, writes_resource, writes })
}

/// Whether a buffer or image store or atomic of a stage may take a descriptor word from a
/// definition that is not proven (C2S.p3a.25, the 7B contract): a written resource with a word of
/// unknown provenance in rdna's own analysis, or a word that an SMEM instruction other than a sized
/// load can overwrite (s_memtime, s_memrealtime, an atomic that returns, a name the decoder does
/// not know) anywhere in the stage. The analysis keeps a register's old provenance across those
/// (analysis.rs, the SMEM arm returns before it sets the destination), so they are checked here, flow-insensitively:
/// the check can only answer "untracked" more often than the truth, never less. A program that
/// does not decode answers yes. Runs once per stage at store load, and only for a stage whose
/// saved kinds have a bound store; never per draw.
pub(in crate::gpu::native_pass) fn untracked_descriptor_words(code: &[u32], spec: &Spec) -> bool {
    use rdna::analysis::Prov;
    use rdna::Enc;
    let Ok(insts) = rdna::decode_program(code) else { return true };
    let plan = rdna::analysis::analyze(&insts, spec.user_sgprs, spec.user_base);
    if plan.resources.iter().any(|res| res.written && res.dwords.iter().any(|word| *word == Prov::Unknown)) {
        return true;
    }
    // The stale value can reach a descriptor word through a copy, pointer arithmetic or a load
    // through it, so any such definition anywhere in a stage that writes through a descriptor
    // answers yes (review of C2S.p3a.25).
    let writes_through_descriptor = insts.iter().any(|inst| match (inst.enc, inst.name()) {
        (Enc::Mubuf | Enc::Mtbuf, Some(name)) => name.contains("_store") || name.contains("_atomic"),
        (Enc::Mimg, Some(name)) => name.starts_with("image_store") || name.starts_with("image_atomic"),
        _ => false,
    });
    writes_through_descriptor && insts.iter().filter(|inst| inst.enc == Enc::Smem).any(|inst| {
        let sized_load = inst.name().is_some_and(|name| (name.starts_with("s_load_") || name.starts_with("s_buffer_load_"))
            && ["dword", "dwordx2", "dwordx4", "dwordx8", "dwordx16"].iter().any(|size| name.ends_with(size)));
        !sized_load
    })
}

/// Clears a stage's no_address_stores in the pair's write facts when its descriptor words are not
/// all proven (`untracked_descriptor_words`). The saved Stores row and kinds::VERSION stay as
/// they are. `vertex` and `pixel` are each stage's code and spec.
pub(in crate::gpu::native_pass) fn check_descriptor_words(
    lowered: &mut Lowered, vertex: (&[u32], &Spec), pixel: Option<(&[u32], &Spec)>,
) {
    let bound = |stage: &LoweredStage| stage.stores.is_some_and(|kinds| kinds.0 & (kinds::BUFFER_STORE | kinds::IMAGE_STORE) != 0);
    let Some(writes) = lowered.writes.as_mut() else { return };
    let untracked = |code: &[u32], spec: &Spec| {
        let start = std::time::Instant::now();
        let untracked = untracked_descriptor_words(code, spec);
        DESCRIPTOR_CHECK_COST.record(start.elapsed());
        untracked
    };
    if writes.no_address_stores[WRITE_STAGE_VERTEX] && bound(&lowered.vertex) && untracked(vertex.0, vertex.1) {
        writes.no_address_stores[WRITE_STAGE_VERTEX] = false;
    }
    if let (Some((stage, _)), Some((code, spec))) = (lowered.pixel.as_ref(), pixel) {
        if writes.no_address_stores[WRITE_STAGE_PIXEL] && bound(stage) && untracked(code, spec) {
            writes.no_address_stores[WRITE_STAGE_PIXEL] = false;
        }
    }
}

/// Information: what the descriptor check costs at store load (once per checked stage).
pub(in crate::gpu::native_pass) static DESCRIPTOR_CHECK_COST: LoadCost = LoadCost::new_named("A7 DESCRIPTOR_CHECK_COST stages");

/// Information: what building PairWrites costs at store load (once per lowered pair, never per draw).
pub(in crate::gpu::native_pass) static PAIR_WRITES_COST: LoadCost = LoadCost::new();

pub(in crate::gpu::native_pass) struct LoadCost {
    label: &'static str,
    count: std::sync::atomic::AtomicU64,
    total_ns: std::sync::atomic::AtomicU64,
    max_ns: std::sync::atomic::AtomicU64,
}

impl LoadCost {
    const fn new() -> Self {
        Self::new_named("A7 PAIR_WRITES_COST pairs")
    }

    const fn new_named(label: &'static str) -> Self {
        use std::sync::atomic::AtomicU64;
        Self { label, count: AtomicU64::new(0), total_ns: AtomicU64::new(0), max_ns: AtomicU64::new(0) }
    }

    fn record(&self, took: std::time::Duration) {
        use std::sync::atomic::Ordering::Relaxed;
        let ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        self.count.fetch_add(1, Relaxed);
        self.total_ns.fetch_add(ns, Relaxed);
        self.max_ns.fetch_max(ns, Relaxed);
    }

    pub(in crate::gpu::native_pass) fn row(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        format!("{}={} total_ns={} max_ns={}", self.label,
            self.count.load(Relaxed), self.total_ns.load(Relaxed), self.max_ns.load(Relaxed))
    }
}

/// Whether the stage reads user word `inst_loc - GS_USER_DATA`, as the old arm's
/// `uses_user_word` does. `None` outside the 32 user words: the caller refuses.
pub(in crate::gpu::native_pass) fn uses_base_word(user_mask: u32, inst_loc: u32) -> Option<bool> {
    let slot = inst_loc.checked_sub(GS_USER_DATA).filter(|&slot| slot < 32)?;
    Some(user_mask >> slot & 1 != 0)
}

/// The old arm's refusal-only CPU-args witness: one Acquire load.
pub(in crate::gpu::native_pass) fn cpu_args_now() -> Option<bool> {
    cpu_args_fact(crate::gpu::shaders::cpu_args_any())
}

/// A clear witness returns `Some(false)`. A set flag returns `None` and the caller refuses.
/// The flag is process-wide. The sealed program must supply the actual fact.
pub(in crate::gpu::native_pass) fn cpu_args_fact(cpu_args_any: bool) -> Option<bool> {
    (!cpu_args_any).then_some(false)
}

/// The recipe's sources are user words, pointer chains and the code address. None is proven
/// equal to a root slot or the stream of `bindings::Word`, so none maps.
pub(in crate::gpu::native_pass) fn to_word(_src: Src) -> Option<Word> {
    None
}

/// The stage's SGPR words in `bindings` form. Any word without a proven `Word` refuses, so a
/// stage always refuses while `to_word` maps nothing (the code address is always a word).
pub(in crate::gpu::native_pass) fn program_interface(stage: &LoweredStage) -> Result<Vec<SgprWord>, Refusal> {
    stage.words.iter()
        .map(|word| to_word(word.src).map(|src| SgprWord { dst: word.dst, src }).ok_or(Refusal::ProgramInterface))
        .collect()
}

// Arena words a native run records through `PartEmitter::issue` over `DeferSink`. The command
// list (`vk::defer::List::put`) copies an array of `n` items of `T` as `ceil(n * size_of::<T>() / 8)`
// 8-byte words, and a null or empty array as none. Every count below is that rule applied to the
// arrays `issue` hands it (walk.rs: `bind`, `descriptors`, `push_bases`; emit.rs: the state
// commands), not a measurement. The command list's own test pins them to the real calls.

const WORD_BYTES: usize = 8;

/// Words of an array of `items` items of `item_bytes` bytes.
pub(in crate::gpu::native_pass) const fn array_words(item_bytes: usize, items: usize) -> usize {
    (item_bytes * items).div_ceil(WORD_BYTES)
}

const WRITE_BYTES: usize = std::mem::size_of::<ash::vk::WriteDescriptorSet<'static>>();
const BUFFER_INFO_BYTES: usize = std::mem::size_of::<ash::vk::DescriptorBufferInfo>();
const IMAGE_INFO_BYTES: usize = std::mem::size_of::<ash::vk::DescriptorImageInfo>();
const VIEWPORT_BYTES: usize = std::mem::size_of::<ash::vk::Viewport>();
const RECT_BYTES: usize = std::mem::size_of::<ash::vk::Rect2D>();
const STAGE_BYTES: usize = std::mem::size_of::<ash::vk::ShaderStageFlags>();
const SHADER_BYTES: usize = std::mem::size_of::<ash::vk::ShaderEXT>();

const _: () = assert!(WRITE_BYTES == 64 && BUFFER_INFO_BYTES == 24 && IMAGE_INFO_BYTES == 24);
const _: () = assert!(VIEWPORT_BYTES == 24 && RECT_BYTES == 16 && STAGE_BYTES == 4 && SHADER_BYTES == 8);

/// Words of one pushed descriptor: its write and its buffer or image info (one item each).
pub(in crate::gpu::native_pass) const DESCRIPTOR_WORDS: usize =
    array_words(WRITE_BYTES, 1) + array_words(if BUFFER_INFO_BYTES > IMAGE_INFO_BYTES { BUFFER_INFO_BYTES } else { IMAGE_INFO_BYTES }, 1);

/// Words of `bind` with `stage_count` stages (2, 3 with a geometry stage, 4 or 5 with the tessellation pair): the stage flags and
/// the shader handles.
pub(in crate::gpu::native_pass) const fn bind_words(stage_count: usize) -> usize {
    array_words(STAGE_BYTES, stage_count) + array_words(SHADER_BYTES, stage_count)
}

/// The most stages one bind names (`Capabilities::MAX_BIND_SLOTS`): the bound of a run opener's bind words.
pub(in crate::gpu::native_pass) const MAX_BIND_SLOTS: usize = super::device::MAX_BIND_SLOTS;

/// Words of `push_bases`: two u32 push constants.
pub(in crate::gpu::native_pass) const PUSH_WORDS: usize = array_words(2 * 4, 1);

/// The most words the state commands record from no earlier state: one viewport and one scissor.
/// Every other state command, and the empty vertex input, records no words.
pub(in crate::gpu::native_pass) const STATE_WORDS_MAX: usize = array_words(VIEWPORT_BYTES, 1) + array_words(RECT_BYTES, 1);

/// Words a run opener records besides its state: the bind, `d_run` descriptors (the SGPR block's
/// and each resource's) and, for a pair with a push interface, the push constants. A uniform pair
/// (`SgprIface::Uniform`) records none. The members after the opener in the run record none.
pub(in crate::gpu::native_pass) const fn run_words(stage_count: usize, d_run: usize, push: bool) -> usize {
    bind_words(stage_count) + DESCRIPTOR_WORDS * d_run + if push { PUSH_WORDS } else { 0 }
}

/// Ops a run opener records besides its state commands and draws: bind, push descriptors, push
/// constants (a push pair only) and the index binding.
pub(in crate::gpu::native_pass) const OPENER_OPS: usize = 4;
/// Ops of each member's draw.
pub(in crate::gpu::native_pass) const DRAW_OPS: usize = 1;

/// Ops of a run opener without its state commands. One push-descriptors op carries all the
/// descriptors, so the count does not depend on `d_run`.
pub(in crate::gpu::native_pass) const fn run_ops(_d_run: usize, push: bool) -> usize {
    if push { OPENER_OPS } else { OPENER_OPS - 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::store::kinds;

    #[test]
    fn pair_writes_cost_row_counts_each_build_and_keeps_the_maximum() {
        let cost = LoadCost::new();
        assert_eq!(cost.row(), "A7 PAIR_WRITES_COST pairs=0 total_ns=0 max_ns=0");
        cost.record(std::time::Duration::from_nanos(70));
        cost.record(std::time::Duration::from_nanos(30));
        assert_eq!(cost.row(), "A7 PAIR_WRITES_COST pairs=2 total_ns=100 max_ns=70");
    }

    fn spec(stage: char, user: u16) -> Spec {
        let mut spec = super::super::store::tests::sample().vs.key_spec().unwrap();
        if stage == 'f' {
            spec.stage = rdna::translate::Stage::Fragment;
        }
        spec.user_sgprs = user;
        spec
    }

    fn row(op: RecipeOp, flags: u16, a: u32, b: u32, c: u32) -> RecipeRow {
        RecipeRow { op, flags, a, b, c }
    }

    const VERTEX: u16 = 1;

    /// A vertex stage with 4 user words: one pointer (user 0), a 4 dword load at 32, one buffer
    /// resource at info dst 36 and one image at 40, each with a binding. The block ends at 54.
    fn rows() -> Vec<RecipeRow> {
        use RecipeOp::*;
        vec![
            row(Stage, VERTEX, 4 << 16, 0b0011, 54),
            row(Sgpr, 0, 7, 0, 44),
            row(UserPointer, 0, 0, 0, 0),
            row(Load, 0, 2, 16, 32 | 4 << 16),
            row(Resource, 0x20, 0, 36, 0),
            row(MemoryWord, 0, 2, 0, 0), row(MemoryWord, 0, 2, 4, 0),
            row(Constant, 0, 0xdead, 0, 0), row(UserWord, 0, 3, 0, 0),
            row(Resource, IMAGE | 0x20, 1, 40, 0),
            row(Constant, 0, 1, 0, 0), row(Constant, 0, 2, 0, 0), row(Constant, 0, 3, 0, 0), row(Constant, 0, 4, 0, 0),
            row(Constant, 0, 5, 0, 0), row(Constant, 0, 6, 0, 0), row(Constant, 0, 7, 0, 0), row(PointerHigh, 0, 2, 8, 0),
            row(Binding, 0, 9, 0, 1), row(Binding, SAMPLED_IMAGE, 3, 1, 1),
            row(Stores, 0, 0, 1, kinds::VERSION),
        ]
    }

    fn bits() -> Vec<ResourceWriteBits> {
        vec![
            ResourceWriteBits { written: false, global: Some(false) },
            ResourceWriteBits { written: false, global: None },
        ]
    }

    /// The direct record has no word for the merged wave's user data address (`RecipeOp::UserAddrPointer`): a stage that reads through it refuses.
    #[test]
    fn a_user_data_address_pointer_row_refuses_in_the_direct_record() {
        let mut rows = rows();
        rows[2] = row(RecipeOp::UserAddrPointer, 0, 30, 0, 0);
        assert!(lower_stage(&rows, &spec('v', 4), Some(&bits()), 0x77).is_err());
    }

    #[test]
    fn a_recipe_lowers_to_its_exact_layout() {
        let lowered = lower_stage(&rows(), &spec('v', 4), Some(&bits()), 0x77).unwrap();
        assert_eq!((lowered.code_hash, lowered.dwords, lowered.iface, lowered.sgpr_binding), (0x77, 54, SgprIface::Push { pc: 0 }, 7));
        assert_eq!((lowered.user_count, lowered.user_mask, lowered.descriptors), (4, 0b0011, 3));
        assert_eq!(&*lowered.pointers, [PtrRef::UserPtr(0)]);
        let word = |dst| lowered.words.iter().find(|word| word.dst == dst).map(|word| word.src);
        for k in 0..4 {
            assert_eq!(word(k), Some(Src::User(k as u8)));
        }
        assert_eq!(word(4), None, "words past the user count are zero");
        for d in 0..4 {
            assert_eq!(word(32 + d), Some(Src::Load { ptr: PtrRef::UserPtr(0), byte: 16 + 4 * d as u32 }));
            assert_eq!(word(36 + d), Some(Src::Info { resource: 0, dword: d as u8 }));
            assert_eq!(word(40 + d), Some(Src::Info { resource: 1, dword: d as u8 }));
        }
        assert_eq!((word(44), word(45)), (Some(Src::CodeBase { high: false }), Some(Src::CodeBase { high: true })));
        assert!(lowered.words.windows(2).all(|pair| pair[0].dst < pair[1].dst));
        let [buffer, image] = &*lowered.resources else { panic!() };
        assert_eq!((buffer.kind, buffer.resource, buffer.binding, buffer.info_dst, buffer.global), (Kind::Buffer, 0, 9, 36, Some(false)));
        let ptr = PtrRef::UserPtr(0);
        assert_eq!(&*buffer.words, [
            Src::Load { ptr, byte: 0 }, Src::Load { ptr, byte: 4 }, Src::Const(0xdead), Src::User(3),
        ]);
        assert_eq!((image.kind, image.binding, image.info_dst, image.words.len()), (Kind::Image, 3, 40, 8));
        assert_eq!(image.words[7], Src::PtrHi(ptr, 8));
        assert!(!buffer.written && !image.written);
    }

    #[test]
    fn a_pixel_stage_pushes_at_four_and_a_pair_keeps_its_saved_word() {
        use RecipeOp::*;
        let rows = vec![row(Stage, 16, 0, 0, 6), row(Sgpr, 0, 0, 4, 0), row(Stores, 0, 0, 1, kinds::VERSION)];
        let pixel = spec('f', 0);
        let vertex = vec![row(Stage, VERTEX, 0, 0, 6), row(Sgpr, 0, 0, 0, 0), row(Stores, 0, 0, 1, kinds::VERSION)];
        let vs_spec = spec('v', 0);
        let vs = StageInput { rows: &vertex, spec: &vs_spec, write_bits: Some(&[]), code_hash: 1 };
        let ps = StageInput { rows: &rows, spec: &pixel, write_bits: Some(&[]), code_hash: 2 };
        let lowered = lower(vs, Some((ps, 0x50))).unwrap();
        assert_eq!(lowered.vertex.iface, SgprIface::Push { pc: 0 });
        let (stage, word) = lowered.pixel.unwrap();
        assert_eq!((stage.iface, word, stage.descriptors, lowered.writes_resource), (SgprIface::Push { pc: 4 }, 0x50, 1, false));
        // The vertex stage's offset on a pixel stage refuses.
        let wrong = StageInput { rows: &vertex, spec: &pixel, write_bits: Some(&[]), code_hash: 2 };
        assert_eq!(lower(vs, Some((wrong, 0))), Err(Refusal::ProgramInterface));
    }

    /// `rows()` as the translator saves a uniform block: the head row marks `sgpr_ubo`, no push constant.
    fn uniform_rows() -> Vec<RecipeRow> {
        let mut rows = rows();
        rows[0].flags = VERTEX | 1 << 8;
        rows[1].flags = 1;
        rows[1].b = u32::MAX;
        rows
    }

    #[test]
    fn a_uniform_block_lowers_with_the_same_words_and_no_push_constant() {
        let (storage, uniform) = (lower_stage(&rows(), &spec('v', 4), Some(&bits()), 0x77).unwrap(), lower_stage(&uniform_rows(), &spec('v', 4), Some(&bits()), 0x77).unwrap());
        assert_eq!((storage.iface, uniform.iface), (SgprIface::Push { pc: 0 }, SgprIface::Uniform));
        // Everything but the interface is the same: the words, the resources, the write facts.
        assert_eq!(LoweredStage { iface: SgprIface::Push { pc: 0 }, ..uniform.clone() }, storage);
        // sgpr_ubo 3 (the other value the translator takes for a uniform block) lowers too.
        let mut three = uniform_rows();
        three[0].flags = VERTEX | 3 << 8;
        assert_eq!(lower_stage(&three, &spec('v', 4), Some(&bits()), 0x77).unwrap(), uniform);
        // A pixel stage has no offset to check either.
        let mut pixel = uniform_rows();
        pixel[0].flags = 16 | 1 << 8;
        assert_eq!(lower_stage(&pixel, &spec('f', 4), Some(&bits()), 0x77).unwrap().iface, SgprIface::Uniform);
        // The uniform block is std140: 54 dwords are 216 bytes, 224 rounded up to 16, in 56 words.
        assert_eq!((uniform.block_range(), uniform.block_words(), storage.block_words(), storage.code_base()), (224, 56, 54, Some(44)));
        assert_eq!(uniform.layout_row(0xab, "vs"),
            "A7 STORE_LOWERED_SGPR prog=00000000000000ab stage=vs iface=uniform binding=7 dwords=54 range=224 code_base=44 users=4");
        assert_eq!(storage.layout_row(0xab, "fs"),
            "A7 STORE_LOWERED_SGPR prog=00000000000000ab stage=fs iface=push binding=7 dwords=54 range=224 code_base=44 users=4");
    }

    #[test]
    fn the_refusals_of_the_sgpr_interface_stand() {
        let refused = |edit: &dyn Fn(&mut Vec<RecipeRow>), spec: &Spec, why: &str| {
            let mut rows = uniform_rows();
            edit(&mut rows);
            assert_eq!(lower_stage(&rows, spec, Some(&bits()), 0), Err(Refusal::ProgramInterface), "{why}");
        };
        let good = spec('v', 4);
        refused(&|rows| rows[1].flags = 2, &good, "a block flag past 1");
        refused(&|rows| rows[1].flags = 0, &good, "a storage block without a push constant");
        refused(&|rows| rows[1].b = 0, &good, "a uniform block with a push constant");
        refused(&|rows| rows[1].b = 4, &good, "a uniform block with a pixel push constant");
        refused(&|rows| rows[0].flags = VERTEX, &good, "a uniform block the head row does not mark");
        refused(&|rows| rows[0].flags = VERTEX | 2 << 8, &good, "an sgpr_ubo value the translator does not take for a uniform block");
        refused(&|rows| rows[0].flags = VERTEX | 4 << 8, &good, "an sgpr_ubo value past 3");
        refused(&|rows| rows[0].flags = VERTEX | 1 << 8 | 1 << 12, &good, "an sgpr_ubo value past 3 with bit 0 set");
        refused(&|_| (), &spec('v', 3), "a user count that differs from the spec, as before");
        assert!(lower_stage(&uniform_rows(), &good, Some(&bits()), 0).is_ok());
        // The storage block's own rules are as they were.
        let mut storage = rows();
        storage[0].flags = VERTEX | 1 << 8;
        assert_eq!(lower_stage(&storage, &good, Some(&bits()), 0).unwrap().iface, SgprIface::Push { pc: 0 });
        storage[1].b = 4;
        assert_eq!(lower_stage(&storage, &good, Some(&bits()), 0), Err(Refusal::ProgramInterface));
    }

    #[test]
    fn a_pair_of_uniform_stages_lowers_and_a_mixed_pair_refuses() {
        let (vs_spec, ps_spec) = (spec('v', 4), spec('f', 4));
        let mut pixel_uniform = uniform_rows();
        pixel_uniform[0].flags = 16 | 1 << 8;
        let mut pixel_push = rows();
        pixel_push[0].flags = 16;
        pixel_push[1].b = 4;
        let bits = bits();
        let pair = |vs_rows: &[RecipeRow], ps_rows: &[RecipeRow]| {
            let vs = StageInput { rows: vs_rows, spec: &vs_spec, write_bits: Some(&bits), code_hash: 1 };
            lower(vs, Some((StageInput { rows: ps_rows, spec: &ps_spec, write_bits: Some(&bits), code_hash: 2 }, 0x50)))
        };
        let both = pair(&uniform_rows(), &pixel_uniform).unwrap();
        assert_eq!((both.vertex.iface, both.pixel.as_ref().unwrap().0.iface), (SgprIface::Uniform, SgprIface::Uniform));
        let push_pair = pair(&rows(), &pixel_push).unwrap();
        assert_eq!((push_pair.vertex.iface, push_pair.pixel.as_ref().unwrap().0.iface), (SgprIface::Push { pc: 0 }, SgprIface::Push { pc: 4 }));
        // A pair has one pipeline layout, with a push constant range or without: a pair that mixes refuses.
        assert_eq!(pair(&uniform_rows(), &pixel_push), Err(Refusal::ProgramInterface));
        assert_eq!(pair(&rows(), &pixel_uniform), Err(Refusal::ProgramInterface));
        // A vertex-only uniform pair is a pair.
        let vs = StageInput { rows: &uniform_rows(), spec: &vs_spec, write_bits: Some(&bits), code_hash: 1 };
        assert!(lower(vs, None).is_ok());
    }

    #[test]
    fn blocks_start_aligned_and_a_uniform_descriptor_carries_its_offset_and_range() {
        let uniform = lower_stage(&uniform_rows(), &spec('v', 4), Some(&bits()), 0).unwrap();
        let storage = lower_stage(&rows(), &spec('v', 4), Some(&bits()), 0).unwrap();
        // A uniform block starts on a multiple of the ubo alignment (64 bytes: 16 words), a storage block where the last ended.
        assert_eq!((uniform.block_start(0, 64), uniform.block_start(1, 64), uniform.block_start(16, 64), uniform.block_start(17, 64)), (0, 16, 16, 32));
        assert_eq!((uniform.block_start(3, 16), uniform.block_start(5, 4)), (4, 8), "never under a uvec4");
        assert_eq!((storage.block_start(17, 64), storage.block_start(3, 256)), (17, 3));
        let Descriptor::Sgpr(binding, block) = uniform.sgpr_descriptor(16) else { panic!() };
        assert_eq!((binding, block), (7, SgprBlock { uniform: true, offset: 64, range: 224 }));
        let Descriptor::Sgpr(binding, block) = storage.sgpr_descriptor(16) else { panic!() };
        assert_eq!((binding, block), (7, SgprBlock::STORAGE));
    }

    #[test]
    fn what_the_draw_cannot_write_refuses_as_program_interface() {
        let base = rows();
        let good = spec('v', 4);
        let bits = bits();
        let lower = |rows: &[RecipeRow], spec: &Spec, bits: Option<&[ResourceWriteBits]>| lower_stage(rows, spec, bits, 0);
        assert!(lower(&base, &good, Some(&bits)).is_ok());
        let refused = |rows: &[RecipeRow], spec: &Spec, bits: Option<&[ResourceWriteBits]>, why: &str| {
            assert_eq!(lower(rows, spec, bits), Err(Refusal::ProgramInterface), "{why}");
        };
        let mut dep = good.clone();
        dep.dep_loads = true;
        refused(&base, &dep, Some(&bits), "dep_loads shifts the user words at run time");
        let edit = |at: usize, change: &dyn Fn(&mut RecipeRow)| {
            let mut rows = base.clone();
            change(&mut rows[at]);
            rows
        };
        refused(&edit(1, &|r| r.flags = 1), &good, Some(&bits), "a uniform SGPR block");
        refused(&edit(1, &|r| r.b = u32::MAX), &good, Some(&bits), "no push constant offset");
        refused(&edit(1, &|r| r.b = 4), &good, Some(&bits), "a vertex stage at the pixel offset");
        refused(&edit(19, &|r| r.flags = 3), &good, Some(&bits), "a storage image has no ResourceKind");
        refused(&edit(19, &|r| r.flags = 4), &good, Some(&bits), "per-mip views have no ResourceKind");
        refused(&edit(18, &|r| r.c = 2), &good, Some(&bits), "one descriptor per item");
        refused(&edit(19, &|r| r.flags = 1 + 4), &good, Some(&bits), "an unknown binding kind");
        refused(&base, &good, None, "no write bits");
        refused(&base, &good, Some(&bits[..1]), "write bits of another resource count");
        let mut written = bits.clone();
        written[0].written = true;
        refused(&base, &good, Some(&written), "write bits that disagree with the recipe flags");
        refused(&base, &spec('v', 3), Some(&bits), "a user count that differs from the spec");
        refused(&edit(3, &|r| r.c = 32 | 3 << 16), &good, Some(&bits), "a load width the layout has no word for");
        refused(&edit(3, &|r| r.c = 36 | 4 << 16), &good, Some(&bits), "two writers of one dword");
        refused(&edit(2, &|r| r.a = 3), &good, Some(&bits), "a pointer past the user words");
        refused(&base[..3], &good, Some(&bits), "a truncated recipe");
    }

    #[test]
    fn a_written_resource_marks_the_pair() {
        let mut rows = rows();
        rows[4].flags |= WRITTEN;
        let mut bits = bits();
        bits[0].written = true;
        let vs_spec = spec('v', 4);
        let vs = StageInput { rows: &rows, spec: &vs_spec, write_bits: Some(&bits), code_hash: 1 };
        let lowered = lower(vs, None).unwrap();
        assert!(lowered.writes_resource);
        assert!(lowered.vertex.resources[0].written && !lowered.vertex.resources[1].written);
        let other = StageInput { rows: &self::rows(), spec: &vs_spec, write_bits: Some(&self::bits()), code_hash: 1 };
        assert!(!lower(other, None).unwrap().writes_resource);
    }

    #[test]
    fn word_counts_equal_what_the_defer_list_records() {
        use crate::gpu::vk::defer;
        use ash::vk::{self, Handle};
        let cbs = [0x6101u64, 0x6102].map(vk::CommandBuffer::from_raw);
        // A claimed list records without touching the device: the loader is never called.
        let loader = ash::ext::shader_object::DeviceFn::load(|_| std::ptr::null());
        defer::claim(cbs);
        let fill = || defer::native_snapshot().map(|snap| (snap.words_len, snap.ops_len)).unwrap();

        let stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::GEOMETRY];
        let handles = [1, 2, 3].map(vk::ShaderEXT::from_raw);
        assert_eq!((bind_words(2), bind_words(3)), (3, 5));
        for count in [2, 3] {
            let before = fill();
            unsafe { defer::bind_shaders(cbs[0], &loader, &stages[..count], &handles[..count]) };
            let after = fill();
            assert_eq!((after.0 - before.0, after.1 - before.1), (bind_words(count), 1), "{count} stages");
        }

        assert_eq!(DESCRIPTOR_WORDS, 11);
        let buffers = [vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(1), offset: 0, range: 8 }; 12];
        let images = [vk::DescriptorImageInfo::default(); 12];
        for items in [1usize, 2, 5, 12] {
            let writes: Vec<_> = (0..items).map(|i| {
                let write = vk::WriteDescriptorSet::default().dst_binding(i as u32);
                // The three descriptor kinds the walk writes: buffers, images and samplers.
                match i % 3 {
                    0 => write.descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffers[i..i + 1]),
                    1 => write.descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&images[i..i + 1]),
                    _ => write.descriptor_type(vk::DescriptorType::SAMPLER).image_info(&images[i..i + 1]),
                }
            }).collect();
            let before = fill();
            assert!(defer::push_descriptors(cbs[0], vk::PipelineBindPoint::GRAPHICS, vk::PipelineLayout::null(), 0, &writes));
            let after = fill();
            assert_eq!((after.0 - before.0, after.1 - before.1), (DESCRIPTOR_WORDS * items, 1), "{items} descriptors");
        }

        // A run opener's word-carrying commands, with a geometry slot and no earlier state.
        use super::super::{
            derive::{DerivedMember, DerivedRun, derive}, device::Capabilities, emit::State,
            record_tests::{Fixture, resolved_defaults},
        };
        let fixture = Fixture::new(1);
        let mut runs = [DerivedRun::default()];
        let mut members = [DerivedMember::default()];
        let derived = derive(&fixture.walk(), &resolved_defaults(), &mut runs, &mut members).unwrap();
        let mut state = State::from_derived(&derived, runs[0]);
        state.color_count = 8;
        state.blend_constants = Some([0; 4]);
        state.logic_op = Some(vk::LogicOp::COPY);
        let caps = Capabilities {
            depth_bounds: true, depth_clamp: true, depth_clip: true, alpha_to_one: true, logic_op: true,
            ..Default::default()
        };
        let device = defer::test_device();
        let before = fill();
        unsafe { defer::bind_shaders(cbs[0], &loader, &stages, &handles) };
        let before_state = fill();
        state.visit(None, caps, |command| unsafe { command.record(cbs[0], &device, &loader) });
        let after_state = fill();
        assert_eq!(STATE_WORDS_MAX, 5);
        assert_eq!(after_state.0 - before_state.0, STATE_WORDS_MAX);
        let writes = [vk::WriteDescriptorSet::default().descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffers[..1]); 4];
        assert!(defer::push_descriptors(cbs[0], vk::PipelineBindPoint::GRAPHICS, vk::PipelineLayout::null(), 0, &writes));
        let before_push = fill();
        let bind_and_descriptors = (before_state.1 - before.1) + (before_push.1 - after_state.1);
        assert_eq!(bind_and_descriptors, run_ops(4, true) - 2);
        unsafe {
            device.cmd_push_constants(cbs[0], vk::PipelineLayout::null(),
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, &[0; 8]);
        }
        let after = fill();
        assert_eq!(PUSH_WORDS, 1);
        assert_eq!(after.0 - before_push.0, PUSH_WORDS);
        assert_eq!(after.0 - before.0, run_words(3, 4, true) + STATE_WORDS_MAX);
        assert_eq!(run_words(3, 4, false), run_words(3, 4, true) - PUSH_WORDS, "a uniform pair records no push word");
        assert_eq!(run_ops(4, false), run_ops(4, true) - 1, "a uniform pair records no push constants op");
        assert_eq!((array_words(0, 3), array_words(1, 0), array_words(1, 1), array_words(8, 1), array_words(9, 1)), (0, 0, 1, 1, 2));
        defer::abandon();
    }

    #[test]
    fn write_slots_name_the_descriptor_slots_of_written_resources() {
        let spec = spec('v', 4);
        let slots = |rows: &[RecipeRow], bits: &[ResourceWriteBits]| lower_stage(rows, &spec, Some(bits), 0).unwrap().write_slots;
        assert_eq!(slots(&rows(), &bits()), Some(0), "read only");
        // The buffer written, bound at slot 5; the image's slot 3 adds nothing.
        let mut written = rows();
        written[4].flags |= WRITTEN;
        written[18].a = 5;
        let mut bits = bits();
        bits[0].written = true;
        assert_eq!(slots(&written, &bits), Some(1 << 5));
        // Both resources written: the image is bound at slot 3.
        written[9].flags |= WRITTEN;
        bits[1].written = true;
        assert_eq!(slots(&written, &bits), Some(1 << 5 | 1 << 3));
        written[18].a = 63;
        assert_eq!(slots(&written, &bits), Some(1 << 63 | 1 << 3));
        written[18].a = 64;
        assert_eq!(slots(&written, &bits), None, "a slot past the 64 bits");
        // A written buffer with no Binding row cannot be placed.
        let mut unbound = written.clone();
        unbound.remove(18);
        assert_eq!(slots(&unbound, &bits), None, "a written resource that has no slot");
        // The SGPR block's binding is never a bit.
        let mut sgpr = rows();
        sgpr[1].a = 2;
        assert_eq!(slots(&sgpr, &self::bits()), Some(0));
    }

    #[test]
    fn the_stores_row_lowers_to_the_stages_kinds_and_nothing_else_moves() {
        let spec = spec('v', 4);
        let lower = |rows: &[RecipeRow]| lower_stage(rows, &spec, Some(&bits()), 0);
        let with = lower(&rows()).unwrap();
        assert_eq!(with.stores, Some(StoreKinds(0)));
        // A kinds mask is read as saved.
        let mut flat = rows();
        flat.last_mut().unwrap().a = kinds::FLAT | kinds::LDS;
        assert_eq!(lower(&flat).unwrap().stores, Some(StoreKinds(kinds::FLAT | kinds::LDS)));
        // No Stores row (a recipe of the previous build), another classifier version, an unnamed
        // bit and a malformed row all lower with unknown stores, and every other field as before.
        let mut without = rows();
        without.pop();
        let mut version = rows();
        version.last_mut().unwrap().c += 1;
        let mut unnamed = rows();
        unnamed.last_mut().unwrap().a = 1 << 20;
        let mut flagged = rows();
        flagged.last_mut().unwrap().flags = 1;
        let mut empty = rows();
        empty.last_mut().unwrap().b = 0;
        for (label, other) in [("no row", without), ("another version", version), ("unnamed bit", unnamed), ("flags", flagged), ("no count", empty)] {
            let lowered = lower(&other).unwrap();
            assert_eq!(lowered.stores, None, "{label}");
            // Unproven stores leave no write slots to name; everything else is as with a row.
            assert_eq!(lowered.write_slots, None, "{label}");
            assert_eq!(LoweredStage { stores: with.stores, write_slots: with.write_slots, ..lowered }, with, "{label}");
        }
        // A Stores row before the end is not a body row.
        let mut middle = rows();
        middle.insert(2, row(RecipeOp::Stores, 0, 0, 1, kinds::VERSION));
        assert_eq!(lower(&middle).err(), Some(Refusal::ProgramInterface));
    }

    /// The `rows()` recipe as a vertex or pixel stage with `mask` as its stores.
    fn stage_rows(stage: char, mask: u32) -> Vec<RecipeRow> {
        let mut rows = rows();
        if stage == 'f' {
            rows[0].flags = 16;
            rows[1].b = 4;
        }
        rows.last_mut().unwrap().a = mask;
        rows
    }

    /// A lowered pair of `vertex` and `pixel` rows (their write bits) with the PS word 0x50.
    fn pair(vertex: (&[RecipeRow], &[ResourceWriteBits]), pixel: Option<(&[RecipeRow], &[ResourceWriteBits])>) -> Lowered {
        let (vs_spec, ps_spec) = (spec('v', 4), spec('f', 4));
        let vs = StageInput { rows: vertex.0, spec: &vs_spec, write_bits: Some(vertex.1), code_hash: 1 };
        let ps = pixel.map(|(rows, bits)| (StageInput { rows, spec: &ps_spec, write_bits: Some(bits), code_hash: 2 }, 0x50));
        lower(vs, ps).unwrap()
    }

    #[test]
    fn a_read_only_pair_with_lds_and_exports_writes_through_nothing() {
        let mask = kinds::LDS | kinds::EXPORT | kinds::ATOMIC;
        let (v, p, b) = (stage_rows('v', mask), stage_rows('f', mask), bits());
        let lowered = pair((&v, &b), Some((&p, &b)));
        let writes = lowered.writes.unwrap();
        assert_eq!(writes, PairWrites { write_bits: [0; WRITE_STAGES], no_address_stores: [true, true] });
        assert!(writes.draw_no_address_stores());
        assert!(!lowered.writes_resource);
        // No pixel stage: it writes nothing and counts as proven.
        let writes = pair((&v, &b), None).writes.unwrap();
        assert_eq!((writes.write_bits, writes.no_address_stores), ([0; WRITE_STAGES], [true, true]));
        assert_eq!((WRITE_STAGE_VERTEX, WRITE_STAGE_PIXEL, std::mem::size_of::<PairWrites>()), (0, 1, 50 + 6));
    }

    /// s_memtime s[4:5]; buffer_store_dword through s[4:7]; s_endpgm, with eight user SGPRs from s0.
    const TIMER_STORE: [u32; 5] = [0xf4900100, 0, 0xe0701000, 0x80010100, 0xbf810000];

    fn user_spec(stage: char) -> Spec {
        let mut spec = spec(stage, 8);
        spec.user_base = 0;
        spec
    }

    #[test]
    fn a_timer_or_unknown_definition_of_a_written_descriptor_is_untracked() {
        let ps = user_spec('f');
        assert!(untracked_descriptor_words(&TIMER_STORE, &ps), "s_memtime overwrites the V# words");
        assert!(!untracked_descriptor_words(&TIMER_STORE[2..], &ps), "the V# is the user SGPRs s[4:7]");
        // s_cbranch_scc0 over the timer: only one path overwrites the descriptor.
        let branch = [0xbf840002, 0xf4900100, 0, 0xe0701000, 0x80010100, 0xbf810000];
        assert!(untracked_descriptor_words(&branch, &ps));
        // s_memtime s[0:1]; s_mov_b32 s4, s0; buffer_store through s[4:7]: the copy carries the stale value.
        let copied = [0xf4900000, 0, 0xbe840300, 0xe0701000, 0x80010100, 0xbf810000];
        assert!(untracked_descriptor_words(&copied, &ps));
        // A timer in a stage that writes through no descriptor changes nothing.
        assert!(!untracked_descriptor_words(&[0xf4900000, 0, 0xbf810000], &ps));
        // A word that does not decode is never proven.
        assert!(untracked_descriptor_words(&[0xffff_ffff], &ps));
    }

    #[test]
    fn an_untracked_descriptor_clears_the_stage_flag_and_keeps_the_saved_rows() {
        let (v, mut p) = (stage_rows('v', 0), stage_rows('f', kinds::BUFFER_STORE));
        p[4].flags |= WRITTEN;
        p[18].a = 5;
        let mut pixel_bits = bits();
        pixel_bits[0].written = true;
        let lowered = pair((&v, &bits()), Some((&p, &pixel_bits)));
        let (vs, ps) = (user_spec('v'), user_spec('f'));
        let mut checked = lowered.clone();
        check_descriptor_words(&mut checked, (&[0xbf810000], &vs), Some((&TIMER_STORE, &ps)));
        let writes = checked.writes.unwrap();
        assert_eq!((writes.write_bits[1], writes.no_address_stores), (1 << 5, [true, false]));
        assert!(!writes.draw_no_address_stores());
        // Only the write facts change: the lowered stages, and so the saved rows they came from, do not.
        assert_eq!((checked.vertex, checked.pixel), (lowered.vertex.clone(), lowered.pixel.clone()));
        let mut clean = lowered.clone();
        check_descriptor_words(&mut clean, (&[0xbf810000], &vs), Some((&TIMER_STORE[2..], &ps)));
        assert!(clean.writes.unwrap().draw_no_address_stores());
    }

    #[test]
    fn a_pixel_slot_sets_its_bit_and_an_address_store_clears_its_stage_flag() {
        let (v, mut p) = (stage_rows('v', kinds::GLOBAL_SADDR), stage_rows('f', kinds::BUFFER_STORE));
        // The pixel stage's buffer is written and bound at slot 5.
        p[4].flags |= WRITTEN;
        p[18].a = 5;
        let mut pixel_bits = bits();
        pixel_bits[0].written = true;
        let lowered = pair((&v, &bits()), Some((&p, &pixel_bits)));
        let writes = lowered.writes.unwrap();
        assert_eq!(writes.write_bits, [0, 1 << 5, 0, 0, 0, 0]);
        assert_eq!(writes.no_address_stores, [false, true], "a buffer store goes through its binding; the global store does not");
        assert!(!writes.draw_no_address_stores());
        // The same pair with a clean vertex stage proves the draw.
        let clean = stage_rows('v', 0);
        let writes = pair((&clean, &bits()), Some((&p, &pixel_bits))).writes.unwrap();
        assert_eq!((writes.write_bits[1], writes.no_address_stores), (1 << 5, [true, true]));
        assert!(writes.draw_no_address_stores());
        // An address store in the pixel stage clears only its flag.
        let ps_flat = stage_rows('f', kinds::FLAT);
        assert_eq!(pair((&clean, &bits()), Some((&ps_flat, &bits()))).writes.unwrap().no_address_stores, [true, false]);
    }

    #[test]
    fn unknown_write_slots_and_unproven_stores_give_no_proof() {
        let (v, b) = (stage_rows('v', 0), bits());
        // A written resource at slot 64 cannot be a bit: the pair has no write facts, and still lowers.
        let mut p = stage_rows('f', kinds::BUFFER_STORE);
        p[4].flags |= WRITTEN;
        p[18].a = 64;
        let mut written = bits();
        written[0].written = true;
        let lowered = pair((&v, &b), Some((&p, &written)));
        assert_eq!(lowered.writes, None);
        assert_eq!(lowered.pixel.as_ref().unwrap().0.write_slots, None);
        assert!(lowered.writes_resource);
        // A VGPR-address global store is no proof, a SMEM store neither.
        for mask in [kinds::GLOBAL_VADDR, kinds::SMEM_ADDRESS, kinds::SMEM_SCRATCH, kinds::SMEM_BUFFER, kinds::SCRATCH, kinds::GDS, kinds::UNKNOWN] {
            let stores = stage_rows('v', mask);
            let writes = pair((&stores, &b), None).writes.unwrap();
            assert_eq!(writes.no_address_stores, [false, true], "{mask:#x}");
            assert!(!writes.draw_no_address_stores(), "{mask:#x}");
        }
        // A record of another classifier version, no record at all and an unnamed bit: the pair
        // still lowers, and the flag is false.
        let mut version = stage_rows('v', 0);
        version.last_mut().unwrap().c = kinds::VERSION + 1;
        let mut none = stage_rows('v', 0);
        none.pop();
        let mut unnamed = stage_rows('v', 0);
        unnamed.last_mut().unwrap().a = 1 << 20;
        for (label, rows) in [("another version", version), ("no row", none), ("unnamed bit", unnamed)] {
            let lowered = pair((&rows, &b), None);
            assert_eq!(lowered.vertex.stores, None, "{label}");
            let writes = lowered.writes.unwrap();
            assert_eq!((writes.no_address_stores, writes.draw_no_address_stores()), ([false, true], false), "{label}");
        }
    }

    #[test]
    fn a_store_free_pair_lowers_as_before_but_for_its_stores() {
        let (b, spec) = (bits(), spec('v', 4));
        let with = rows();
        let mut before = rows();
        before.pop();
        let new = lower_stage(&with, &spec, Some(&b), 7).unwrap();
        let old = lower_stage(&before, &spec, Some(&b), 7).unwrap();
        assert_eq!((old.stores, old.write_slots, old.bound_slots), (None, None, Some(0)));
        assert_eq!(new, LoweredStage { stores: Some(StoreKinds(0)), write_slots: Some(0), ..old });
        let (v, p) = (stage_rows('v', 0), stage_rows('f', 0));
        let lowered = pair((&v, &b), Some((&p, &b)));
        assert!(!lowered.writes_resource);
        assert_eq!(lowered.vertex.write_slots, Some(0));
        assert_eq!(lowered.pixel.as_ref().unwrap().0.write_slots, Some(0));
    }

    #[test]
    fn a_store_through_no_binding_closes_write_slots_and_writes_resource() {
        let b = bits();
        let clean = stage_rows('v', 0);
        // Each store the bound-resource analysis cannot see, in either stage, in the vertex or the pixel
        // position: the stage's slots are unknown and C2-W's `c2:stage_writes` gate sees a write.
        for mask in [kinds::GLOBAL_VADDR, kinds::GLOBAL_SADDR, kinds::FLAT, kinds::SCRATCH, kinds::SMEM_ADDRESS,
            kinds::SMEM_SCRATCH, kinds::SMEM_BUFFER, kinds::GDS, kinds::UNKNOWN, kinds::FLAT | kinds::ATOMIC | kinds::LDS]
        {
            let (v, p) = (stage_rows('v', mask), stage_rows('f', mask));
            let vertex_only = pair((&v, &b), None);
            assert_eq!((vertex_only.vertex.write_slots, vertex_only.vertex.bound_slots), (None, Some(0)), "{mask:#x}");
            assert!(vertex_only.writes_resource, "vertex {mask:#x}");
            let pixel = pair((&clean, &b), Some((&p, &b)));
            assert_eq!((pixel.vertex.write_slots, pixel.pixel.as_ref().unwrap().0.write_slots), (Some(0), None), "{mask:#x}");
            assert!(pixel.writes_resource, "pixel {mask:#x}");
            // The 7B facts keep the bound slots and say the address stores are not proven.
            let writes = pixel.writes.unwrap();
            assert_eq!((writes.write_bits, writes.no_address_stores), ([0; WRITE_STAGES], [true, false]), "{mask:#x}");
        }
        // A record that cannot be read as proven closes them the same way.
        let mut version = stage_rows('v', 0);
        version.last_mut().unwrap().c += 1;
        let mut none = stage_rows('v', 0);
        none.pop();
        for (label, rows) in [("another version", version), ("no row", none)] {
            let lowered = pair((&rows, &b), None);
            assert_eq!(lowered.vertex.write_slots, None, "{label}");
            assert!(lowered.writes_resource, "{label}");
        }
        // What it must not close: stores through bindings, LDS, exports and atomics of those.
        for mask in [0, kinds::BUFFER_STORE, kinds::IMAGE_STORE | kinds::ATOMIC, kinds::LDS | kinds::EXPORT | kinds::ATOMIC] {
            let rows = stage_rows('v', mask);
            let lowered = pair((&rows, &b), None);
            assert_eq!(lowered.vertex.write_slots, Some(0), "{mask:#x}");
            assert!(!lowered.writes_resource, "{mask:#x}");
        }
        // A written bound resource still names its slot, and still marks the pair.
        let mut rows = stage_rows('v', kinds::BUFFER_STORE);
        rows[4].flags |= WRITTEN;
        rows[18].a = 5;
        let mut written = bits();
        written[0].written = true;
        let lowered = pair((&rows, &written), None);
        assert_eq!((lowered.vertex.write_slots, lowered.vertex.bound_slots), (Some(1 << 5), Some(1 << 5)));
        assert!(lowered.writes_resource);
        // And with an address store beside it: no slots to name, one to carry for 7B.
        rows.last_mut().unwrap().a = kinds::BUFFER_STORE | kinds::SMEM_ADDRESS;
        let lowered = pair((&rows, &written), None);
        assert_eq!((lowered.vertex.write_slots, lowered.vertex.bound_slots), (None, Some(1 << 5)));
        assert_eq!(lowered.writes.unwrap().write_bits[0], 1 << 5);
    }

    #[test]
    fn the_cpu_args_fact_follows_the_live_flag() {
        let any = crate::gpu::shaders::cpu_args_any();
        assert_eq!(cpu_args_fact(any), if any { None } else { Some(false) });
        // The flag only goes up: a later read is never lower.
        assert!(crate::gpu::shaders::cpu_args_any() || !any);
    }

    #[test]
    fn base_word_facts_follow_the_user_mask() {
        let mask = 0b1010_0101u32 | 1 << 31;
        for inst_loc in 0..0x100u32 {
            let expected = (GS_USER_DATA..GS_USER_DATA + 32).contains(&inst_loc)
                .then(|| mask >> (inst_loc - GS_USER_DATA) & 1 != 0);
            assert_eq!(uses_base_word(mask, inst_loc), expected, "inst_loc {inst_loc:#x}");
        }
        assert_eq!(uses_base_word(0, 0), None);
        assert_eq!(cpu_args_fact(false), Some(false));
        assert_eq!(cpu_args_fact(true), None);
    }

    #[test]
    fn nothing_maps_to_a_bindings_word_so_a_stage_refuses_its_interface() {
        for src in [Src::User(0), Src::CodeBase { high: true }, Src::Const(1),
            Src::Load { ptr: PtrRef::Pc(0), byte: 0 }, Src::Info { resource: 0, dword: 0 }] {
            assert!(to_word(src).is_none());
        }
        let lowered = lower_stage(&rows(), &spec('v', 4), Some(&bits()), 0).unwrap();
        assert_eq!(program_interface(&lowered).err(), Some(Refusal::ProgramInterface));
        assert!(matches!(Kind::Sampler { compare: true }.read_kind(), ResourceKind::Sampler { compare: true }));
    }
}

/// A recipe shaped like family 1's vertex stage (DRAFT-P3A-WORDS section 3): the root pair at user
/// words 0 and 1, the start instance at word 2 (overwritten by `gl_BaseInstance` at SGPR 10), a
/// pointer chain off the root, two groups of loads and two buffers.
#[cfg(test)]
pub(in crate::gpu::native_pass::direct) mod family {
    use super::*;
    use super::super::store::kinds;

    pub const DWORDS: u32 = 31;
    pub const CODE_BASE: u32 = 29;

    pub fn spec(user: u16) -> Spec {
        let mut spec = super::super::store::tests::sample().vs.key_spec().unwrap();
        spec.user_sgprs = user;
        spec.user_base = 8;
        spec.base_instance_sgpr = Some(10);
        spec
    }

    pub fn row(op: RecipeOp, flags: u16, a: u32, b: u32, c: u32) -> RecipeRow {
        RecipeRow { op, flags, a, b, c }
    }

    /// Pointers: 0 user pair; 1 `[R]`; 2 `[R + 8]`; 3 `[R + 0x10]`.
    pub fn rows() -> Vec<RecipeRow> {
        use RecipeOp::*;
        vec![
            row(Stage, 1, 3 << 16, 0b011, DWORDS),
            row(Sgpr, 0, 7, 0, CODE_BASE),
            row(UserPointer, 0, 0, 0, 0),
            row(MemoryPointer, 0, 2, 0, 0),
            row(MemoryPointer, 0, 2, 8, 0),
            row(MemoryPointer, 0, 2, 0x10, 0),
            // 16 dwords at `[R + 8] + 0xc0` into block words 3 to 18; 2 at `+ 0x1c0` into 19 and 20.
            row(Load, 0, 4, 0xc0, 3 | 16 << 16),
            row(Load, 0, 4, 0x1c0, 19 | 2 << 16),
            // A V# at `[R] + 0x10`, and another at `[R + 0x10] + 0x10`. Info blocks at 21 and 25.
            row(Resource, 0x20, 0, 21, 0),
            row(MemoryWord, 0, 3, 0x10, 0), row(MemoryWord, 0, 3, 0x14, 0),
            row(MemoryWord, 0, 3, 0x18, 0), row(MemoryWord, 0, 3, 0x1c, 0),
            row(Resource, 0x20, 1, 25, 0),
            row(MemoryWord, 0, 5, 0x10, 0), row(MemoryWord, 0, 5, 0x14, 0),
            row(MemoryWord, 0, 5, 0x18, 0), row(MemoryWord, 0, 5, 0x1c, 0),
            row(Binding, 0, 9, 0, 1), row(Binding, 0, 2, 1, 1),
            row(Stores, 0, 0, 1, kinds::VERSION),
        ]
    }

    pub fn bits() -> Vec<ResourceWriteBits> {
        vec![ResourceWriteBits { written: false, global: Some(false) }; 2]
    }

    pub fn stage() -> LoweredStage {
        lower_stage(&rows(), &spec(3), Some(&bits()), 0xfa11).unwrap()
    }

    pub fn lowered() -> Lowered {
        let vertex = stage();
        let writes = pair_writes(&vertex, None);
        Lowered { vertex, pixel: None, writes_resource: false, writes }
    }
}

#[cfg(test)]
mod word_tests {
    use super::family::{self, row};
    use super::*;

    #[test]
    fn the_family_recipe_lowers_to_its_evaluator_words() {
        let stage = family::stage();
        assert_eq!(&*stage.pointers, [PtrRef::UserPtr(0), PtrRef::Mem(0, 0), PtrRef::Mem(0, 8), PtrRef::Mem(0, 0x10)]);
        assert_eq!((stage.user_count, stage.user_mask, stage.base_instance, stage.dwords), (3, 0b011, Some(2), 31));
        // Three memory pointers, the two groups of loads, and one group of descriptor words each.
        assert_eq!(stage.reads, 3 + 2 + 2);
        let words = &*stage.sgpr_words;
        // The resolver's info words (21 to 28) are not the evaluator's.
        assert!(words.iter().all(|word| !(21..29).contains(&word.dst)));
        let at = |dst: u16| words.iter().find(|word| word.dst == dst).map(|word| word.src);
        assert_eq!((at(0), at(2)), (Some(Word::User(0)), Some(Word::User(2))));
        assert_eq!(at(3), Some(Word::Load { ptr: 2, byte: 0xc0 }));
        assert_eq!(at(18), Some(Word::Load { ptr: 2, byte: 0xc0 + 60 }));
        assert_eq!(at(20), Some(Word::Load { ptr: 2, byte: 0x1c4 }));
        assert_eq!((at(29), at(30)), (Some(Word::CodeBase { high: false }), Some(Word::CodeBase { high: true })));
        assert_eq!(&*stage.resources[0].descriptor, [0x10, 0x14, 0x18, 0x1c].map(|byte| Word::Load { ptr: 1, byte }));
        assert_eq!(&*stage.resources[1].descriptor, [0x10, 0x14, 0x18, 0x1c].map(|byte| Word::Load { ptr: 3, byte }));
    }

    #[test]
    fn every_source_but_the_resolvers_has_an_evaluator_word() {
        let pointers = [PtrRef::UserPtr(0), PtrRef::Pc(0x40), PtrRef::Mem(1, 8)];
        assert_eq!(extended_word(Src::User(3), &pointers), Some(Word::User(3)));
        assert_eq!(extended_word(Src::Load { ptr: pointers[2], byte: 12 }, &pointers), Some(Word::Load { ptr: 2, byte: 12 }));
        assert_eq!(extended_word(Src::CodeBase { high: true }, &pointers), Some(Word::CodeBase { high: true }));
        assert_eq!(extended_word(Src::Const(7), &pointers), Some(Word::Const(7)));
        assert_eq!(extended_word(Src::PtrLo(pointers[1], 4), &pointers), Some(Word::PtrLo { ptr: 1, bias: 4 }));
        assert_eq!(extended_word(Src::PtrHi(pointers[0], 4), &pointers), Some(Word::PtrHi { ptr: 0, bias: 4 }));
        assert_eq!(extended_word(Src::Info { resource: 0, dword: 1 }, &pointers), None);
        // A pointer the stage does not hold has no ordinal.
        assert_eq!(extended_word(Src::Load { ptr: PtrRef::Pc(8), byte: 0 }, &pointers), None);
    }

    #[test]
    fn equal_pointers_share_one_ordinal_and_the_bounds_refuse() {
        use RecipeOp::*;
        let stage = |rows: &[RecipeRow], dwords: u32| {
            let mut all = vec![row(Stage, 1, 3 << 16, 0b011, dwords), row(Sgpr, 0, 7, 0, dwords - 2), row(UserPointer, 0, 0, 0, 0)];
            all.extend_from_slice(rows);
            lower_stage(&all, &family::spec(3), Some(&[]), 0)
        };
        // Two rows for `[R + 8]`: the loads through either use the one pointer.
        let shared = stage(&[
            row(MemoryPointer, 0, 2, 8, 0), row(MemoryPointer, 0, 2, 8, 0),
            row(Load, 0, 3, 0, 3 | 1 << 16), row(Load, 0, 4, 4, 4 | 1 << 16),
        ], 40).unwrap();
        assert_eq!(&*shared.pointers, [PtrRef::UserPtr(0), PtrRef::Mem(0, 8)]);
        assert_eq!(shared.sgpr_words.iter().filter(|word| matches!(word.src, Word::Load { ptr: 1, .. })).count(), 2);
        // 63 further distinct pointers make 64; one more is too many.
        let pointers = |n: u32| (0..n).map(|i| row(MemoryPointer, 0, 2, 8 * i, 0)).collect::<Vec<_>>();
        assert_eq!(stage(&pointers(63), 40).unwrap().pointers.len(), 64);
        assert_eq!(stage(&pointers(64), 40).err(), Some(Refusal::ProgramInterface));
        // One memory pointer and 63 one-dword loads that cannot share a copy are 64 reads; 64 loads are 65.
        let loads = |n: u32| {
            let mut rows = vec![row(MemoryPointer, 0, 2, 0, 0)];
            rows.extend((0..n).map(|i| row(Load, 0, 3, 8 * i, (10 + i) | 1 << 16)));
            rows
        };
        assert_eq!(stage(&loads(63), 400).unwrap().reads, 64);
        assert_eq!(stage(&loads(64), 400).err(), Some(Refusal::ProgramInterface));
    }
    #[test]
    fn the_base_instance_word_is_the_spec_sgpr_less_the_user_base() {
        for (sgpr, user, expected) in [(Some(10), 3, Some(2)), (Some(8), 3, Some(0)), (Some(11), 3, None), (Some(7), 3, None), (None, 3, None)] {
            let mut spec = family::spec(user);
            spec.base_instance_sgpr = sgpr;
            let stage = lower_stage(&family::rows(), &spec, Some(&family::bits()), 0).unwrap();
            assert_eq!(stage.base_instance, expected, "{sgpr:?}");
        }
    }

    #[test]
    fn the_sealed_record_types_convert_the_walks_reads() {
        let header = PacketHeader {
            entry: 0x100, root_user: 0, pair_count: 0, pairs_matched: 0, hash: 1, complete: true, instance: Some(0),
            wave: Some(32), inputs: None, colors: None, early: None, user_end_plus_one: std::num::NonZeroU8::new(4),
        };
        assert_eq!(header.user_end(), Some(3));
        assert_eq!(StageHeader::from(Ok::<_, ()>(Some(header))), StageHeader::Header(header));
        assert_eq!(StageHeader::from(Ok::<_, ()>(None)), StageHeader::Absent);
        assert_eq!(StageHeader::from(Err::<Option<PacketHeader>, _>("gap")), StageHeader::Unread);
    }
}
