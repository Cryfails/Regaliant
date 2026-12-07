//! The symbolic CPU inputs carried by a native driver stage.

use super::kinds::{self, StoreKinds};
use super::{Binding, Bytes, MAX_CODE_WORDS, StageRecord, put_u32};
use crate::gpu::shaders::Translated;
use ash::vk;
use rdna::analysis::{Prov, Ptr, ResKind};
use rdna::translate::{self as tr, BindingKind, Spec, Stage};

// A stage gets one recipe row per word of the maximum admitted code extent.
// Longer expressions refuse instead of widening the per-stage storage budget.
pub(super) const MAX_ROWS: usize = MAX_CODE_WORDS;
const NONE: u32 = u32::MAX;
const CAP: &str = "recipe_overflow";
const MODE: &str = "recipe_unsupported_mode";
const PROVENANCE: &str = "recipe_unknown_provenance";
const INVALID: &str = "recipe_invalid";
const LAYOUT: &str = "recipe_layout_differs";
const WRITE_BITS: &str = "recipe_write_bits_differ";

/// The binding operands are symbolic. Pointer operands are indices into this
/// stage's rows. User indices refer to user data before register-base addition.
#[repr(u16)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecipeOp {
    Stage = 1,
    Sgpr,
    UserPointer,
    PcPointer,
    MemoryPointer,
    Load,
    Resource,
    UserWord,
    Constant,
    MemoryWord,
    PointerLow,
    PointerHigh,
    Binding,
    Stores,
}

impl RecipeOp {
    fn read(tag: u16) -> Option<Self> {
        use RecipeOp::*;
        [Stage, Sgpr, UserPointer, PcPointer, MemoryPointer, Load, Resource, UserWord,
            Constant, MemoryWord, PointerLow, PointerHigh, Binding, Stores]
            .get(usize::from(tag.checked_sub(1)?)).copied()
    }

    fn pointer(self) -> bool {
        matches!(self, Self::UserPointer | Self::PcPointer | Self::MemoryPointer)
    }
}

/// One row is four little-endian dwords on disk and 16 bytes in the arena.
///
/// Stage: flags = Vulkan stage | SGPR storage mode << 8, a = user base |
/// count << 16, b = user dependency mask, c = SGPR block dwords.
/// Sgpr: a = binding slot, b = PC offset or u32::MAX, c = code address dword.
/// Pointer: a = user index, PC low, or parent row, b = PC high or byte offset.
/// Load: flags = data-only, a = pointer row, b = byte offset, c = destination |
/// width << 16. Resource: flags = kind and access flags, a = original index,
/// b = info destination, c = extent (bit 9 in flags means present).
/// Resource words follow in descriptor order, with pointer row/value in a and
/// offset/bias in b. Binding: flags = kind (including compare sampler),
/// a = slot, b = original resource index, c = descriptor count.
/// Stores (always the last row of a stage, one per stage): flags = 0, a = the store kinds mask
/// (`kinds`), b = instructions scanned (at least one), c = the classifier version (`kinds::VERSION`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecipeRow {
    pub op: RecipeOp,
    pub flags: u16,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

const _: () = assert!(std::mem::size_of::<RecipeRow>() == 16);

#[derive(Clone)]
pub(super) struct Recipes {
    pub vs: Vec<RecipeRow>,
    pub fs: Option<Vec<RecipeRow>>,
}

// Resource kinds in the recipe. Bits 4–9 are written/read/formatted/atomic,
// contiguous descriptor block, and extent present, respectively.
const BUFFER: u16 = 0;
const IMAGE: u16 = 1;
const SAMPLER: u16 = 2;
const GLOBAL: u16 = 3;
const WRITTEN: u16 = 1 << 4;
const EXTENT: u16 = 1 << 9;
/// An image resource that is a table of T#s (`ResKind::ImageTable`, compute stages only), its descriptor words those of
/// the table's base: a V# (four words, `TABLE_V`) or a pointer (two words, `TABLE_PTR`, its length in the extent). Bits 2
/// and 3 of the kind field, which `IMAGE` leaves clear: `lower_stage` (the graphics lane) reads neither and refuses.
const TABLE_V: u16 = 1 << 2;
const TABLE_PTR: u16 = 1 << 3;
const TABLE_BITS: u16 = TABLE_V | TABLE_PTR;

// Output kinds. The two sampler forms can refer to the same resource index.
const STORAGE_BUFFER: u16 = 0;
const SAMPLED_IMAGE: u16 = 1;
const IMAGE_ALT: u16 = 2;
const STORAGE_IMAGE: u16 = 3;
const IMAGE_MIPS: u16 = 4;
const SAMPLE: u16 = 5;
const COMPARE_SAMPLE: u16 = 6;
/// A graphics stage's loop-watchdog buffer (`BindingKind::Watchdog`): a PC safety record, not one of the game's
/// inputs. Its Binding row names the slot only (b = 0, c = 1); a compute program's watchdog has no row.
const WATCHDOG: u16 = 7;
/// An image table's binding (`BindingKind::ImageArray`, compute stages only): `tr::IMAGE_TABLE_LEN` sampled images.
const IMAGE_ARRAY: u16 = 8;

fn stage_flag(stage: Stage) -> Result<u32, &'static str> {
    match stage {
        Stage::Vertex => Ok(vk::ShaderStageFlags::VERTEX.as_raw()),
        Stage::Fragment => Ok(vk::ShaderStageFlags::FRAGMENT.as_raw()),
        Stage::Compute => Ok(vk::ShaderStageFlags::COMPUTE.as_raw()),
    }
}

fn supported(spec: &Spec) -> bool {
    !spec.batched && !spec.addresses && spec.gpu_loads == 0 && spec.gpu_res == 0
        && spec.sgpr_ubo <= 3
        && spec.sgpr_pc.is_none_or(|pc| pc == tr::sgpr_pc_offset(spec.stage))
}

fn word_count(kind: u16) -> u32 {
    match kind {
        BUFFER | SAMPLER => 4,
        IMAGE => 8,
        GLOBAL => 2,
        _ => 0,
    }
}

/// The descriptor words of a resource row's flags: an image table has those of its base (a V# or a pointer).
fn row_words(flags: u16) -> u32 {
    match flags & TABLE_BITS {
        0 => word_count(flags & 3),
        TABLE_V => 4,
        TABLE_PTR => 2,
        _ => 0,
    }
}

fn binding_type(flags: u16, resource: u16) -> Option<(vk::DescriptorType, u32)> {
    use vk::DescriptorType as Vk;
    Some(match (flags, resource) {
        (STORAGE_BUFFER, BUFFER | GLOBAL) => (Vk::STORAGE_BUFFER, 1),
        (SAMPLED_IMAGE | IMAGE_ALT, IMAGE) => (Vk::SAMPLED_IMAGE, 1),
        (STORAGE_IMAGE, IMAGE) => (Vk::STORAGE_IMAGE, 1),
        (IMAGE_MIPS, IMAGE) => (Vk::STORAGE_IMAGE, tr::MIP_VIEWS),
        (IMAGE_ARRAY, IMAGE) => (Vk::SAMPLED_IMAGE, tr::IMAGE_TABLE_LEN),
        (SAMPLE | COMPARE_SAMPLE, SAMPLER) => (Vk::SAMPLER, 1),
        _ => return None,
    })
}

struct Projection {
    rows: Vec<RecipeRow>,
    users: u32,
    user_count: u32,
}

impl Projection {
    fn add(&mut self, op: RecipeOp, flags: u16, a: u32, b: u32, c: u32) -> Result<u32, &'static str> {
        let index = self.rows.len();
        if index == MAX_ROWS { return Err(CAP); }
        self.rows.push(RecipeRow { op, flags, a, b, c });
        Ok(index as u32)
    }

    fn user(&mut self, first: u32, width: u32) -> Result<(), &'static str> {
        self.users |= user_mask(self.user_count, first, width)?;
        Ok(())
    }

    fn pointer(&mut self, mut pointer: &Ptr) -> Result<u32, &'static str> {
        let mut offsets = Vec::new();
        while let Ptr::Mem(parent, offset) = pointer {
            if self.rows.len() + offsets.len() >= MAX_ROWS { return Err(CAP); }
            offsets.push(*offset);
            pointer = parent;
        }
        let mut index = match *pointer {
            Ptr::User(first) => {
                let first = u32::from(first);
                self.user(first, 2)?;
                self.add(RecipeOp::UserPointer, 0, first, 0, 0)?
            }
            Ptr::Pc(offset) => self.add(RecipeOp::PcPointer, 0, offset as u32, (offset >> 32) as u32, 0)?,
            Ptr::Mem(..) => unreachable!(),
        };
        for offset in offsets.into_iter().rev() {
            index = self.add(RecipeOp::MemoryPointer, 0, index, offset, 0)?;
        }
        Ok(index)
    }

    fn word(&mut self, prov: &Prov) -> Result<(), &'static str> {
        let (op, a, b) = match prov {
            Prov::User(index) => {
                self.user(u32::from(*index), 1)?;
                (RecipeOp::UserWord, u32::from(*index), 0)
            }
            Prov::Const(value) => (RecipeOp::Constant, *value, 0),
            Prov::Mem(ptr, offset) => (RecipeOp::MemoryWord, self.pointer(ptr)?, *offset),
            Prov::PtrLo(ptr, bias) => (RecipeOp::PointerLow, self.pointer(ptr)?, *bias),
            Prov::PtrHi(ptr, bias) => (RecipeOp::PointerHigh, self.pointer(ptr)?, *bias),
            Prov::Unknown | Prov::Table(..) => return Err(PROVENANCE),
        };
        self.add(op, 0, a, b, 0)?;
        Ok(())
    }
}

fn user_mask(count: u32, first: u32, width: u32) -> Result<u32, &'static str> {
    if first.checked_add(width).is_none_or(|end| end > count || end > tr::SGPR_DATA_USER) {
        return Err(PROVENANCE);
    }
    Ok(((1 << width) - 1) << first)
}

/// Whether an image table has a form in the recipe: read only, its base read as a V# (four words) or a pointer (two), the
/// plan having seen the instruction that indexes it.
fn table_form(res: &rdna::analysis::Resource) -> bool {
    !res.written && res.table.is_some() && matches!(res.dwords.len(), 2 | 4)
}

/// Which clause of `project`'s mode checks refuses a stage as `recipe_unsupported_mode`, by name (a report for
/// a saved frame's pairs, lane F1: what a refusal needs). `None`: the mode checks admit it.
pub(super) fn mode_clause(t: &Translated) -> Option<&'static str> {
    let spec = &t.spec;
    if spec.batched { return Some("spec_batched"); }
    if spec.addresses { return Some("spec_addresses"); }
    if spec.gpu_loads != 0 { return Some("spec_gpu_loads"); }
    if spec.gpu_res != 0 { return Some("spec_gpu_res"); }
    if spec.sgpr_ubo > 3 { return Some("spec_sgpr_ubo_over_3"); }
    if spec.sgpr_pc.is_some_and(|pc| pc != tr::sgpr_pc_offset(spec.stage)) { return Some("spec_sgpr_pc_offset"); }
    if t.out.batched { return Some("out_batched"); }
    if t.out.bary_gs.is_some() { return Some("out_bary_gs"); }
    let [sgpr, outputs @ ..] = t.out.bindings.as_slice() else { return Some("no_bindings") };
    if !matches!(sgpr.kind, BindingKind::SgprData | BindingKind::SgprUniform) { return Some("first_binding_not_sgpr"); }
    if t.plan.resources.iter().any(|res| res.kind == ResKind::ImageTable && !table_form(res)) { return Some("resource_image_table"); }
    outputs.iter().find_map(|output| match output.kind {
        BindingKind::Buffer(_) | BindingKind::Image(_) | BindingKind::ImageAlt(_) | BindingKind::StorageImage(_)
            | BindingKind::StorageImageMips(_) | BindingKind::ImageArray(_) | BindingKind::Sampler(_) | BindingKind::CompareSampler(_)
            | BindingKind::Watchdog => None,
        BindingKind::Gds => Some("binding_gds"),
        BindingKind::Debug => Some("binding_debug"),
        BindingKind::LodStats => Some("binding_lod_stats"),
        BindingKind::Address(_) => Some("binding_address"),
        BindingKind::Marks => Some("binding_marks"),
        BindingKind::SgprData | BindingKind::SgprUniform => Some("binding_sgpr_twice"),
    })
}

/// What a Binding row binds: the kinds the draw lane can bind and the rest by one name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum BindingClass {
    Buffer,
    Image,
    Sampler,
    CompareSampler,
    /// The stage's loop-watchdog scratch buffer (its `res` is 0 and means nothing).
    Watchdog,
    /// A storage image (a stage that stores to a T#): `res` is its plan resource index.
    StorageImage,
    /// An image table's array (`IMAGE_TABLE_LEN` sampled images): `res` is its plan resource index.
    ImageTable,
    Other,
}

/// The Binding rows of a stage's recipe: (descriptor slot, resource index, class), in row order.
pub(super) fn binding_rows(rows: &[RecipeRow]) -> Vec<(u32, u32, BindingClass)> {
    rows.iter().filter(|row| row.op == RecipeOp::Binding).map(|row| (row.a, row.b, match row.flags {
        STORAGE_BUFFER => BindingClass::Buffer,
        SAMPLED_IMAGE => BindingClass::Image,
        SAMPLE => BindingClass::Sampler,
        COMPARE_SAMPLE => BindingClass::CompareSampler,
        WATCHDOG => BindingClass::Watchdog,
        STORAGE_IMAGE => BindingClass::StorageImage,
        IMAGE_ARRAY => BindingClass::ImageTable,
        _ => BindingClass::Other,
    })).collect()
}

/// What a compute dispatch needs of a stored program's recipe (lane G's `ComputeSlots`): the SGPR block's slot, and
/// each Binding row as (descriptor slot, resource index, the reason a dispatch cannot fill it, whether it is the
/// per-mip array of a storage image). None when the rows have no Sgpr row.
pub(super) fn dispatch_slots(rows: &[RecipeRow]) -> Option<(u32, Vec<(u32, u32, Option<&'static str>, bool)>)> {
    let sgpr = rows.iter().find(|row| row.op == RecipeOp::Sgpr)?.a;
    let list = rows.iter().filter(|row| row.op == RecipeOp::Binding).map(|row| (row.a, row.b, match row.flags {
        STORAGE_BUFFER | SAMPLED_IMAGE | STORAGE_IMAGE | SAMPLE | IMAGE_MIPS | IMAGE_ARRAY => None,
        IMAGE_ALT => Some("image_alt"),
        COMPARE_SAMPLE => Some("compare_sampler"),
        _ => Some("binding_unknown"),
    }, row.flags == IMAGE_MIPS)).collect();
    Some((sgpr, list))
}

pub(super) fn project(t: &Translated, record: &StageRecord, layout: &[Binding]) -> Result<Vec<RecipeRow>, &'static str> {
    let spec = &t.spec;
    if !supported(spec) || t.out.batched || t.out.bary_gs.is_some() { return Err(MODE); }
    let stage = stage_flag(spec.stage)?;
    let plan = &t.plan;
    let [sgpr, outputs @ ..] = t.out.bindings.as_slice() else { return Err(MODE) };
    if !matches!(sgpr.kind, BindingKind::SgprData | BindingKind::SgprUniform) { return Err(MODE); }
    // The v1 recipe admits u16 destinations and resource indices.
    if plan.resources.len() > usize::from(u16::MAX) || plan.loads.len() > MAX_ROWS { return Err(CAP); }
    let mut p = Projection { rows: Vec::new(), users: 0, user_count: u32::from(spec.user_sgprs) };
    let dims = u32::from(spec.user_base) | p.user_count << 16;
    p.add(RecipeOp::Stage, stage as u16 | u16::from(spec.sgpr_ubo) << 8, dims, 0, 0)?;
    p.add(RecipeOp::Sgpr, u16::from(sgpr.kind == BindingKind::SgprUniform),
        sgpr.binding, t.out.sgpr_pc.unwrap_or(NONE), 0)?;
    let mut dst = tr::SGPR_DATA_USER;
    for (index, load) in plan.loads.iter().enumerate() {
        if !matches!(load.dwords, 1 | 2 | 4 | 8 | 16) || dst + load.dwords > u32::from(u16::MAX) {
            return Err(CAP);
        }
        let ptr = p.pointer(&load.ptr)?;
        p.add(RecipeOp::Load, u16::from(plan.load_data.get(index).copied().unwrap_or(false)),
            ptr, load.offset, dst | load.dwords << 16)?;
        dst += load.dwords;
    }
    for (index, res) in plan.resources.iter().enumerate() {
        // An image table (any stage) is an image resource whose words are those of the table's base, a V# or a pointer,
        // and whose length is the V#'s range or the extent the analysis proved. It is read only (a written one has no
        // form: `table_form`).
        let (kind, table) = match res.kind {
            ResKind::Buffer => (BUFFER, 0),
            ResKind::Global => (GLOBAL, 0),
            ResKind::Image => (IMAGE, 0),
            ResKind::Sampler => (SAMPLER, 0),
            ResKind::ImageTable if table_form(res) => match res.dwords.len() {
                4 => (IMAGE, TABLE_V),
                2 => (IMAGE, TABLE_PTR),
                _ => return Err(PROVENANCE),
            },
            ResKind::ImageTable => return Err(MODE),
        };
        let words = if table == 0 { word_count(kind) } else { row_words(table) };
        if (table == 0 && res.table.is_some()) || res.dwords.len() as u32 != words { return Err(PROVENANCE); }
        let kind = kind | table;
        let flags = kind | (u16::from(res.written) << 4) | (u16::from(res.read) << 5)
            | (u16::from(res.formatted) << 6) | (u16::from(res.atomic) << 7)
            | (u16::from(plan.blocks.get(index).copied().unwrap_or(false)) << 8)
            | (u16::from(if table != 0 { res.proven_extent.is_some() } else { res.extent.is_some() }) << 9);
        // A table's length is the native path's proven one (`Resource::proven_extent`); the other resources' extent is
        // the old core's, unchanged.
        let extent = if table != 0 { res.proven_extent } else { res.extent };
        p.add(RecipeOp::Resource, flags, index as u32, dst, extent.unwrap_or(0))?;
        dst += tr::RES_INFO_DWORDS;
        for word in &res.dwords { p.word(word)?; }
    }
    for output in outputs {
        if output.kind == BindingKind::Watchdog {
            // A compute program's loop watchdog is a PC safety buffer, not one of the game's inputs: it has no row
            // (`compute::ComputeProgram::watchdog` names its slot; the record's layout carries it). A graphics stage's
            // has a row naming its slot, which only the saved-frame draw lane fills (the live native pass lowers no
            // such row: `plan::kind_of` has no kind for it).
            if spec.stage != Stage::Compute {
                p.add(RecipeOp::Binding, WATCHDOG, output.binding, 0, 1)?;
            }
            continue;
        }
        let (kind, index, count) = match output.kind {
            BindingKind::Buffer(i) => (STORAGE_BUFFER, i, 1),
            BindingKind::Image(i) => (SAMPLED_IMAGE, i, 1),
            BindingKind::ImageAlt(i) => (IMAGE_ALT, i, 1),
            BindingKind::StorageImage(i) => (STORAGE_IMAGE, i, 1),
            BindingKind::StorageImageMips(i) => (IMAGE_MIPS, i, tr::MIP_VIEWS),
            BindingKind::Sampler(i) => (SAMPLE, i, 1),
            BindingKind::CompareSampler(i) => (COMPARE_SAMPLE, i, 1),
            BindingKind::ImageArray(i) => (IMAGE_ARRAY, i, tr::IMAGE_TABLE_LEN),
            _ => return Err(MODE),
        };
        if index >= plan.resources.len() { return Err(INVALID); }
        p.add(RecipeOp::Binding, kind, output.binding, index as u32, count)?;
    }
    // The same words the translator decoded (`Sources::check` translates `record.code`).
    let (stores, scanned) = kinds::scan(&record.code)?;
    p.add(RecipeOp::Stores, 0, stores.0, scanned, kinds::VERSION)?;
    let dwords = tr::sgpr_data_dwords(plan);
    if dwords > u32::from(u16::MAX) { return Err(CAP); }
    p.rows[0].b = p.users;
    p.rows[0].c = dwords;
    p.rows[1].c = dst;
    validate(&p.rows, spec, record, layout)?;
    Ok(p.rows)
}

/// Validate once, before any Vulkan work. Destinations and original resource
/// indices are derived in order, independent of the saved operands.
pub(super) fn validate(rows: &[RecipeRow], spec: &Spec, record: &StageRecord, layout: &[Binding]) -> Result<(), &'static str> {
    use RecipeOp::*;
    if !supported(spec) { return Err(MODE); }
    let [head, sgpr, rest @ .., tail] = rows else { return Err(INVALID) };
    let stage = stage_flag(spec.stage)?;
    let user_count = u32::from(spec.user_sgprs);
    if head.op != Stage || head.flags != stage as u16 | u16::from(spec.sgpr_ubo) << 8
        || head.a != u32::from(spec.user_base) | user_count << 16
        || user_count > tr::SGPR_DATA_USER || head.c > u32::from(u16::MAX)
        || sgpr.op != Sgpr || sgpr.flags > 1 || sgpr.b != spec.sgpr_pc.unwrap_or(NONE)
        || (sgpr.flags == 1 && (!matches!(spec.sgpr_ubo, 1 | 3) || sgpr.b != NONE))
    {
        return Err(INVALID);
    }
    // The Stores row closes every stage: no other flags, only bits this build names, one or more
    // instructions. Its version (`c`) is not checked here: a record of another classifier version
    // lowers as unknown (`plan::lower_stage`).
    if tail.op != Stores || tail.flags != 0 || tail.a & !kinds::KNOWN != 0 || tail.b == 0 {
        return Err(INVALID);
    }
    let mut expected = layout.iter().filter(|row| row.stages == stage);
    let ty = if sgpr.flags == 1 { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER };
    let mut bind = |slot, ty: vk::DescriptorType, count| {
        (expected.next() == Some(&super::Binding { slot, kind: ty.as_raw() as u32, count, stages: stage }))
            .then_some(()).ok_or(LAYOUT)
    };
    bind(sgpr.a, ty, 1)?;
    let writes = record.write_bits.as_deref().ok_or("recipe_write_bits_absent")?;
    let mut resources: Vec<(u16, bool)> = Vec::new();
    let mut tables = 0u32;
    let mut remaining_words = 0;
    let mut users = 0;
    let mut dst = tr::SGPR_DATA_USER;
    let mut bindings_started = false;
    let mut watchdog = false;
    for (i, row) in rest.iter().enumerate() {
        let RecipeRow { op, flags, a, b, c } = *row;
        let pointer = |index| rows[..i + 2].get(index as usize).is_some_and(|row| row.op.pointer());
        if bindings_started && op != Binding { return Err(INVALID); }
        match op {
            UserPointer if flags == 0 && b == 0 && c == 0 => users |= user_mask(user_count, a, 2)?,
            PcPointer if flags == 0 && c == 0 => {}
            MemoryPointer if flags == 0 && c == 0 && pointer(a) => {}
            Load if resources.is_empty() && flags <= 1 && pointer(a)
                && c & 0xffff == dst && matches!(c >> 16, 1 | 2 | 4 | 8 | 16) => dst += c >> 16,
            Resource if remaining_words == 0 && flags & !0x3ff == 0 && (flags & EXTENT != 0 || c == 0)
                && a as usize == resources.len() && b == dst => {
                let kind = flags & 3;
                let table = flags & TABLE_BITS;
                // An image table: an image row, of any stage, that is read only, with one of the two word forms.
                if table != 0 && (kind != IMAGE || table == TABLE_BITS || flags & WRITTEN != 0) {
                    return Err(INVALID);
                }
                let global = match kind { BUFFER => Some(false), GLOBAL => Some(true), _ => None };
                let bits = writes.get(resources.len()).ok_or(WRITE_BITS)?;
                if (bits.written, bits.global) != (flags & WRITTEN != 0, global) { return Err(WRITE_BITS); }
                resources.push((kind, table != 0));
                dst += tr::RES_INFO_DWORDS;
                tables += u32::from(table != 0);
                remaining_words = row_words(flags);
            }
            UserWord | Constant | MemoryWord | PointerLow | PointerHigh
                if flags == 0 && c == 0 && remaining_words != 0 => {
                match op {
                    UserWord if b == 0 => users |= user_mask(user_count, a, 1)?,
                    Constant if b == 0 => {}
                    MemoryWord | PointerLow | PointerHigh if pointer(a) => {}
                    _ => return Err(INVALID),
                }
                remaining_words -= 1;
            }
            Binding if remaining_words == 0 && flags == WATCHDOG => {
                // One per graphics stage, never a compute program's; it names a slot and no resource.
                if spec.stage == tr::Stage::Compute || watchdog || b != 0 || c != 1 { return Err(INVALID); }
                watchdog = true;
                bindings_started = true;
                bind(a, vk::DescriptorType::STORAGE_BUFFER, 1)?;
            }
            Binding if remaining_words == 0 => {
                bindings_started = true;
                let &(kind, table) = resources.get(b as usize).ok_or(INVALID)?;
                let (ty, count) = binding_type(flags, kind).ok_or(MODE)?;
                // The table's one binding is its array; the array is for a table alone.
                if table != (flags == IMAGE_ARRAY) { return Err(MODE); }
                if c != count { return Err(LAYOUT); }
                bind(a, ty, count)?;
            }
            _ => return Err(INVALID),
        }
    }
    if expected.next().is_some() { return Err(LAYOUT); }
    if resources.len() != writes.len() { return Err(WRITE_BITS); }
    if remaining_words != 0 || users != head.b || dst != sgpr.c
        || head.c != dst + 2 + tr::IMAGE_TABLE_LEN * tables + tr::ADDR_HEADER_DWORDS + tr::ADDR_INFO_DWORDS * resources.len() as u32
    {
        return Err(INVALID);
    }
    Ok(())
}

/// The store kinds and instruction count a stage's closing Stores row saves, when the row is there
/// and made by this classifier version. None: no such row, or another version: unknown.
pub(in crate::gpu::native_pass) fn stores(rows: &[RecipeRow]) -> Option<(StoreKinds, u32)> {
    let tail = rows.last()?;
    (tail.op == RecipeOp::Stores && tail.flags == 0 && tail.a & !kinds::KNOWN == 0 && tail.b != 0
        && tail.c == kinds::VERSION).then_some((StoreKinds(tail.a), tail.b))
}

pub(super) fn write(out: &mut Vec<u8>, rows: &[RecipeRow]) -> Result<(), &'static str> {
    if !(2..=MAX_ROWS).contains(&rows.len()) { return Err(CAP); }
    put_u32(out, rows.len() as u32);
    for row in rows {
        for word in [u32::from(row.op as u16) | u32::from(row.flags) << 16, row.a, row.b, row.c] {
            put_u32(out, word);
        }
    }
    Ok(())
}

pub(super) fn read(input: &mut Bytes<'_>) -> Result<Vec<RecipeRow>, String> {
    let count = input.len(MAX_ROWS).map_err(|_| CAP)?;
    if count < 2 { return Err("recipe_missing".into()); }
    let mut bytes = Bytes(input.take(16 * count)?);
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let tag = bytes.u32()?;
        let op = RecipeOp::read(tag as u16).ok_or(INVALID)?;
        rows.push(RecipeRow { op, flags: (tag >> 16) as u16, a: bytes.u32()?, b: bytes.u32()?, c: bytes.u32()? });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{exec, shaders};

    /// The sample stage (a lone `s_endpgm`), its projected rows and what validation needs.
    fn fixture() -> (Vec<RecipeRow>, Spec, StageRecord, Vec<Binding>) {
        let mut program = super::super::tests::sample();
        program.vs.write_bits = Some(Vec::new());
        let spec = program.vs.key_spec().unwrap();
        let t = shaders::translate_code_unkept(&program.vs.code, program.vs.code_hash, spec.clone()).unwrap();
        let (_, _, bindings) = exec::draw::a7_layout(&t, None, program.push);
        let rows = project(&t, &program.vs, &bindings).unwrap();
        (rows, spec, program.vs, bindings)
    }

    #[test]
    fn every_stage_closes_with_one_stores_row() {
        let (rows, spec, record, bindings) = fixture();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[2], RecipeRow { op: RecipeOp::Stores, flags: 0, a: 0, b: 1, c: kinds::VERSION });
        assert_eq!(stores(&rows), Some((StoreKinds(0), 1)));
        assert_eq!(validate(&rows, &spec, &record, &bindings), Ok(()));
        // The row survives the file form.
        let mut bytes = Vec::new();
        write(&mut bytes, &rows).unwrap();
        assert_eq!(read(&mut Bytes(&bytes)).unwrap(), rows);
    }

    #[test]
    fn a_graphics_stages_watchdog_has_a_row_naming_its_slot_that_only_the_draw_lane_reads() {
        let mut program = super::super::tests::sample();
        program.vs.write_bits = Some(Vec::new());
        let spec = program.vs.key_spec().unwrap();
        let mut t = shaders::translate_code_unkept(&program.vs.code, program.vs.code_hash, spec.clone()).unwrap();
        assert_eq!(mode_clause(&t), None);
        t.out.bindings.push(tr::Binding { binding: 7, kind: BindingKind::Watchdog });
        // The translation's own binding is no refusal any more: the clause is gone, the row names the slot.
        assert_eq!(mode_clause(&t), None);
        let (_, _, bindings) = exec::draw::a7_layout(&t, None, program.push);
        let rows = project(&t, &program.vs, &bindings).unwrap();
        let at = rows.iter().position(|row| row.op == RecipeOp::Binding).unwrap();
        assert_eq!(rows[at], RecipeRow { op: RecipeOp::Binding, flags: WATCHDOG, a: 7, b: 0, c: 1 });
        assert_eq!(validate(&rows, &spec, &program.vs, &bindings), Ok(()));
        assert_eq!(binding_rows(&rows), vec![(7, 0, BindingClass::Watchdog)]);
        // The live native pass lowers no such row: it refuses the stage (it never reads one as a resource).
        assert!(super::super::super::plan::lower_stage(&rows, &spec, program.vs.write_bits.as_deref(), program.vs.code_hash).is_err());
        // Never twice, never a resource, never another slot than the layout's.
        let check = |rows: &[RecipeRow]| validate(rows, &spec, &program.vs, &bindings);
        let mut twice = rows.clone();
        twice.insert(at, rows[at]);
        assert_eq!(check(&twice), Err(INVALID));
        let mut resource = rows.clone();
        resource[at].b = 1;
        assert_eq!(check(&resource), Err(INVALID));
        let mut other = rows.clone();
        other[at].a = 8;
        assert_eq!(check(&other), Err(LAYOUT));
        let mut missing = rows.clone();
        missing.remove(at);
        assert_eq!(check(&missing), Err(LAYOUT), "the layout has a binding no row names");
    }

    #[test]
    fn a_bad_or_missing_stores_row_is_recipe_invalid() {
        let (rows, spec, record, bindings) = fixture();
        let check = |rows: &[RecipeRow]| validate(rows, &spec, &record, &bindings);
        assert_eq!(check(&rows[..2]), Err(INVALID), "a missing tail");
        assert_eq!(check(&rows[..1]), Err(INVALID));
        let edit = |change: &dyn Fn(&mut RecipeRow)| {
            let mut edited = rows.clone();
            change(edited.last_mut().unwrap());
            edited
        };
        assert_eq!(check(&edit(&|row| row.op = RecipeOp::Constant)), Err(INVALID), "a wrong tail op");
        assert_eq!(check(&edit(&|row| row.op = RecipeOp::Binding)), Err(INVALID), "a binding row as the tail");
        for bit in [11, 12, 15, 19, 31] {
            assert_eq!(check(&edit(&|row| row.a |= 1 << bit)), Err(INVALID), "an unknown bit {bit}");
        }
        assert_eq!(check(&edit(&|row| row.flags = 1)), Err(INVALID), "flags on the tail");
        assert_eq!(check(&edit(&|row| row.b = 0)), Err(INVALID), "no instructions scanned");
        // A Stores row anywhere but last is not a body row.
        let mut middle = rows.clone();
        middle.insert(2, rows[2]);
        assert_eq!(check(&middle), Err(INVALID));
        // Every named bit, and another classifier version, still validate.
        assert_eq!(check(&edit(&|row| row.a = kinds::KNOWN)), Ok(()));
        let other = edit(&|row| row.c = kinds::VERSION + 1);
        assert_eq!(check(&other), Ok(()));
        assert_eq!(stores(&other), None, "another version reads as unknown");
        assert_eq!(stores(&edit(&|row| row.a = 1 << 11)), None);
        assert_eq!(stores(&[]), None);
    }
}
