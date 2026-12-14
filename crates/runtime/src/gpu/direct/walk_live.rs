//! The live program side of the walk. Each material's vertex and pixel stage is read from the game's
//! own shader headers and matched to the startup store by its registered version
//! (`store_client::resolve_at_seal`), then checked field by field against the walk's derived shape.
//! The store keeps saved recipes, not a state-run plan, so a run's SGPR blocks and raw descriptor
//! words are valued here from the walk's root, its members' start instances and checked guest reads
//! (`bindings::evaluate_stage`), and its descriptors come from those words through the resolver.
//!
//! Values are used only after a settled source proves the read ranges and a reread agrees. The
//! optional `record_native` entry uses `native_order::NativeOrder` for the caller's queue.
//! When that entry runs, a range with a pending writer, a pending effect, an unrun or
//! unknown writer, or any event since the epoch refuses `order_unproven` with that cause before
//! any descriptor is resolved. No source at all refuses the same way.

use std::cell::{Cell, RefCell};

use ash::vk;

use super::super::readers::{PacketHeader, packet_header};
use super::bindings::{
    Cx, Descriptor, Descriptors, Guest, GuestWords, INFO_DWORDS, PartWords, Program, ProgramPlan, ProgramSource,
    ResourceResolver, SgprBlock, StageEval, StagePlan, Tally, UserWords, Values, evaluate_stage,
};
use super::counts::ThreadCounts;
use super::derive::{ProgramShape, title};
use super::device::Capabilities;
use super::part::{GS_USER_DATA, Refusal};
use super::plan::{Kind, Lowered, LoweredStage, SgprIface, Src};
use super::record::{DefaultRow, NativeWalk, NotOwned, Stage};
use super::ring::{RING_BYTES, Upload};
use super::store::{Binding, PreparedObjects};
use super::native_order::{NativeOrder, OrderView};
use super::store_client::{self, SettleSource, Settled, SpanKind};
use super::walk::{IndexBinding, Mode, Outcome, PreparedRun, Scratch, Sink, Window, record_selected};

// The header stage kinds (`readers::shader`).
const PIXEL: u8 = 1;
const VERTEX: u8 = 2;
/// The widest logged read: a group of sixteen dwords.
const REREAD_BYTES: usize = 64;

fn refused(refusal: Refusal) -> NotOwned {
    NotOwned::reason(refusal.name())
}

/// What one run gives its saved recipe: the walk's root (title data, receipt checked by `derive`), the
/// first member's start instance, and whether another member's differs (card data).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedInput {
    pub root: u64,
    pub start: u32,
    pub starts_vary: bool,
}

#[derive(Clone, Debug)]
pub(super) struct SavedResource {
    pub resource: u16,
    pub kind: Kind,
    pub binding: u32,
    pub info_dst: u16,
    pub written: bool,
    pub global: Option<bool>,
    /// The raw descriptor words the recipe read.
    pub words: Vec<u32>,
}

#[derive(Clone, Debug)]
pub(super) struct SavedStage {
    pub pixel: bool,
    pub iface: SgprIface,
    pub sgpr_binding: u32,
    pub dwords: u16,
    /// The stage's SGPR block, the resolver's `Info` words still zero.
    pub words: Vec<u32>,
    pub resources: Vec<SavedResource>,
    /// The resources the block's `Info` words name.
    pub info: Vec<u16>,
}

/// One run's saved recipe values, and the program's descriptor layout.
#[derive(Default)]
pub struct SavedRun {
    pub(super) stages: Vec<SavedStage>,
    pub(super) layout: &'static [Binding],
}

impl SavedRun {
    fn fill(&mut self, entry: &Entry, words: &PartWords) -> Result<(), NotOwned> {
        let interface = NotOwned::reason("program_interface");
        self.stages.clear();
        self.layout = entry.layout;
        let lowered = entry.lowered;
        for (pixel, stage) in [(false, Some(&lowered.vertex)), (true, lowered.pixel.as_ref().map(|(stage, _)| stage))] {
            let Some(stage) = stage else { continue };
            let block = words.sgpr(0, pixel).ok_or(interface)?;
            let mut resources = Vec::with_capacity(stage.resources.len());
            for (i, resource) in stage.resources.iter().enumerate() {
                let (id, raw) = words.descriptor(0, pixel, i).ok_or(interface)?;
                if id != resource.resource || raw.len() != resource.descriptor.len() { return Err(interface); }
                resources.push(SavedResource {
                    resource: id, kind: resource.kind, binding: resource.binding, info_dst: resource.info_dst,
                    written: resource.written, global: resource.global, words: raw.to_vec(),
                });
            }
            let info = stage.words.iter().filter_map(|word| match word.src {
                Src::Info { resource, .. } => Some(resource),
                _ => None,
            }).collect();
            self.stages.push(SavedStage {
                pixel, iface: stage.iface, sgpr_binding: stage.sgpr_binding, dwords: stage.dwords,
                words: block.to_vec(), resources, info,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PixelFacts {
    wave: Option<u8>,
    inputs: Option<u32>,
    colors: Option<[u8; 8]>,
    early: Option<bool>,
}

/// What the registrations and the game's headers say about a material's pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Facts {
    vs_hash: u64,
    /// 0 without a pixel stage, as in `ProgramShape`.
    ps_hash: u64,
    vs_wave: Option<u8>,
    instance: Option<u32>,
    ps: Option<PixelFacts>,
}

impl Facts {
    fn read(vs: PacketHeader, ps: Option<PacketHeader>) -> Result<Self, NotOwned> {
        let vs_hash = store_client::registered_content(vs).ok_or(NotOwned::reason("stage.vertex.content_hash"))?;
        let ps_hash = match ps {
            Some(header) => store_client::registered_content(header).ok_or(NotOwned::reason("stage.pixel.content_hash"))?,
            None => 0,
        };
        Ok(Self {
            vs_hash, ps_hash, vs_wave: vs.wave, instance: vs.instance,
            ps: ps.map(|header| PixelFacts { wave: header.wave, inputs: header.inputs, colors: header.colors, early: header.early }),
        })
    }

    /// Every field the walk's shape carries must be the store pair's own.
    fn check(&self, shape: &ProgramShape) -> Result<(), NotOwned> {
        let differs = |field| Err(NotOwned::at(field, "store_pair_differs", 0));
        if shape.vs_hash != self.vs_hash { return differs("stage.vertex.content_hash"); }
        if shape.ps_hash != self.ps_hash { return differs("stage.pixel.content_hash"); }
        if self.vs_wave != Some(shape.spec.vs_wave_size) { return differs("spec.vertex.wave_size"); }
        if self.instance != Some(shape.spec.instance_location) { return differs("spec.vertex.instance_location"); }
        match (shape.spec.ps, self.ps) {
            (None, None) => Ok(()),
            (Some(want), Some(have)) => {
                if have.wave != Some(want.wave_size) { return differs("spec.pixel.wave_size"); }
                if have.inputs != Some(want.input_address) { return differs("spec.pixel.input_address"); }
                if have.colors.as_ref().map(|colors| &colors[..]) != Some(&want.color_exports[..]) {
                    return differs("spec.pixel.color_export_formats");
                }
                if have.early != Some(want.early_tests.enabled) { return differs("spec.pixel.early_tests"); }
                Ok(())
            }
            _ => differs("stage.pixel"),
        }
    }
}

/// One material's pair as the store holds it.
struct Entry {
    facts: Facts,
    handle: u16,
    objects: PreparedObjects,
    lowered: &'static Lowered,
    layout: &'static [Binding],
    vs: PacketHeader,
    ps: Option<PacketHeader>,
}

fn stage_plan(stage: &LoweredStage) -> StagePlan<'_> {
    // The saved recipe's words; its resources are valued by `saved_run`, never by `lower_stage`.
    StagePlan {
        code_hash: stage.code_hash, dwords: stage.dwords, iface: stage.iface, sgpr_binding: stage.sgpr_binding,
        words: &stage.sgpr_words, resources: &[],
    }
}

impl Entry {
    fn program(&self) -> Program<'_> {
        Program {
            shaders: self.objects.shaders,
            set_layout: self.objects.set_layout,
            pipeline_layout: self.objects.pipeline_layout,
            plan: ProgramPlan {
                vertex: stage_plan(&self.lowered.vertex),
                pixel: self.lowered.pixel.as_ref().map(|(stage, _)| stage_plan(stage)),
                // A translated vertex stage reads its streams through buffer descriptors (RDNA has no
                // fixed-function vertex fetch) and has no draw index input.
                empty_vertex_input: true,
                reads_draw_index: false,
            },
        }
    }
}

/// The objects the walk's sink binds: shader objects, the push set at 0 and the pair's push range.
fn interface(objects: &PreparedObjects, lowered: &Lowered, max_push_size: u32) -> Result<(), NotOwned> {
    let refuse = |field| Err(NotOwned::reason(field));
    let null = vk::ShaderEXT::null();
    let pixel = lowered.pixel.as_ref().map(|(stage, _)| stage);
    let uniform = lowered.vertex.iface.is_uniform();
    // The sink pushes the program's set at index 0; a bindless program's own set is at 1.
    if objects.bindless { return refuse("program_bindless"); }
    if objects.shaders.vertex == null || objects.shaders.geometry != null || (objects.shaders.fragment != null) != pixel.is_some() {
        return refuse("foreign_shader");
    }
    if !objects.push || objects.sgpr_pc == uniform || objects.set_layout == vk::DescriptorSetLayout::null()
        || objects.pipeline_layout == vk::PipelineLayout::null()
    {
        return refuse("program_interface");
    }
    if pixel.is_some_and(|stage| stage.iface.is_uniform() != uniform) { return refuse("program_sgpr_layout"); }
    let ranges = objects.interface().push_ranges;
    let pushed = if uniform {
        ranges.is_empty()
    } else {
        max_push_size >= 8 && matches!(ranges, [range] if range.offset == 0 && range.size == 8
            && range.stage_flags == (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT))
    };
    if !pushed { return refuse("program_push_range"); }
    if [Some(&lowered.vertex), pixel].into_iter().flatten()
        .any(|stage| usize::from(stage.descriptors) != 1 + stage.resources.len())
    {
        return refuse("program_interface");
    }
    Ok(())
}

fn stage_header(stage: Stage, kind: u8, read: &dyn Fn(u64, &mut [u8]) -> Option<()>) -> Result<PacketHeader, NotOwned> {
    let field = if kind == VERTEX { "stage.vertex.header" } else { "stage.pixel.header" };
    let header = packet_header(stage.header, kind, read, read).map_err(|_| NotOwned::reason(field))?;
    // The header the title names must be whole and enter at the stage's own entry.
    if !header.complete || header.entry != stage.entry { return Err(NotOwned::at(field, "header_entry_differs", 0)); }
    Ok(header)
}

struct Evaluation<'g, 'o> {
    mem: &'g mut dyn GuestWords,
    order: Option<&'o mut dyn SettleSource>,
    words: PartWords,
    tally: Tally,
}

/// The startup store as the walk's program source, for one walk.
pub(super) struct StoreSource<'g, 'o> {
    entries: Vec<Entry>,
    eval: RefCell<Evaluation<'g, 'o>>,
    /// The last lookup's refusal by name (a miss reports `store_miss` to the walk).
    refused: Cell<Option<NotOwned>>,
}

impl<'g, 'o> StoreSource<'g, 'o> {
    fn from_entries(entries: Vec<Entry>, mem: &'g mut dyn GuestWords, order: Option<&'o mut dyn SettleSource>) -> Self {
        Self {
            entries,
            eval: RefCell::new(Evaluation { mem, order, words: PartWords::default(), tally: Tally::default() }),
            refused: Cell::new(None),
        }
    }

    /// Every material's pair: its headers from the game, its registered version and the store's
    /// objects, recipe and layout. Any material the store cannot serve refuses the walk.
    pub(super) fn seal(
        walk: &NativeWalk<'_>, mem: &'g mut dyn GuestWords, order: Option<&'o mut dyn SettleSource>,
    ) -> Result<Self, NotOwned> {
        let ctx = crate::gpu::vk::try_ctx().ok_or(NotOwned::reason("device_unavailable"))?;
        let device = ctx.direct.as_ref().ok_or(NotOwned::reason("device_unavailable"))?;
        let store = device.store.as_ref().ok_or(NotOwned::reason("store_miss"))?;
        let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let read = |address: u64, dst: &mut [u8]| crate::mem::copy_checked_diagnostic(address, dst, generation);
        let mut entries = Vec::with_capacity(walk.materials.len());
        for material in walk.materials {
            let vs = stage_header(title(material.vertex, "stage.vertex")?, VERTEX, &read)?;
            let ps = title(material.pixel, "stage.pixel")?.map(|stage| stage_header(stage, PIXEL, &read)).transpose()?;
            let pair = store_client::resolve_at_seal(vs, ps).map_err(refused)?;
            let objects = store_client::objects(pair.handle).ok_or(NotOwned::reason("store_miss"))?;
            let lowered = store.lowered(pair.handle).ok_or(NotOwned::reason("store_miss"))?.map_err(refused)?;
            let (_, _, layout) = store.binding_layout(pair.handle).ok_or(NotOwned::reason("store_miss"))?;
            interface(&objects, lowered, ctx.limits.max_push_constants_size)?;
            entries.push(Entry { facts: Facts::read(vs, ps)?, handle: pair.handle, objects, lowered, layout, vs, ps });
        }
        Ok(Self::from_entries(entries, mem, order))
    }

    pub(super) fn refused(&self) -> Option<NotOwned> {
        self.refused.get()
    }

    fn find(&self, key: ProgramShape) -> Result<&Entry, NotOwned> {
        let mut found: Option<&Entry> = None;
        let mut first = None;
        for entry in &self.entries {
            match entry.facts.check(&key) {
                Ok(()) => match found {
                    // Two materials of one shape on different pairs: the shape does not name the pair.
                    Some(other) if other.handle != entry.handle => return Err(NotOwned::reason("program_shape_ambiguous")),
                    _ => found = Some(entry),
                },
                Err(reason) => { first.get_or_insert(reason); }
            }
        }
        found.ok_or(first.unwrap_or(NotOwned::reason("store_miss")))
    }

    fn evaluate(&self, entry: &Entry, run: SavedInput, out: &mut SavedRun) -> Result<(), NotOwned> {
        let mut guard = self.eval.borrow_mut();
        let eval = &mut *guard;
        eval.words.clear();
        let epoch = eval.order.as_deref_mut().map(|order| order.settle_epoch());
        {
            let PartWords { values, reads } = &mut eval.words;
            let mut cx = Cx { mem: &mut *eval.mem, log: reads, tally: &mut eval.tally };
            evaluate_pair(&mut cx, values, entry, run).map_err(refused)?;
        }
        let (Some(order), Some(epoch)) = (eval.order.as_deref_mut(), epoch) else {
            return Err(NotOwned::reason("order_unproven"));
        };
        if let Settled::Unknown(cause) = order.settled(&eval.words.reads, SpanKind::Packets, &epoch) {
            return Err(NotOwned::at("order_unproven", cause, 0));
        }
        // A proved answer still needs a reread.
        for (address, bytes) in eval.words.reads.ranges() {
            let mut again = [0u8; REREAD_BYTES];
            let again = again.get_mut(..bytes.len()).ok_or(NotOwned::reason("bind_reread"))?;
            eval.mem.copy(address, again).map_err(|_| refused(Refusal::BindRead))?;
            if again != bytes { return Err(NotOwned::reason("bind_reread_differs")); }
        }
        out.fill(entry, &eval.words)
    }
}

impl ProgramSource for StoreSource<'_, '_> {
    fn lookup(&self, key: ProgramShape) -> Option<Program<'_>> {
        match self.find(key) {
            Ok(entry) => Some(entry.program()),
            Err(reason) => {
                self.refused.set(Some(reason));
                None
            }
        }
    }

    fn saved_run(&self, key: ProgramShape, run: SavedInput, out: &mut SavedRun) -> Option<Result<(), NotOwned>> {
        Some(self.find(key).and_then(|entry| self.evaluate(entry, run, out)))
    }
}

/// The pair's SGPR blocks and descriptor words, by the rules of the part path (`store_client`'s
/// `evaluate_run`): the header's user range is the stage's, the start instance sits at the word the
/// header names, and the root at the stage's direct-slot table entry.
fn evaluate_pair(cx: &mut Cx<'_>, values: &mut Values, entry: &Entry, run: SavedInput) -> Result<(), Refusal> {
    let lowered = entry.lowered;
    let pixel = match (&lowered.pixel, entry.ps) {
        (None, None) => None,
        (Some((stage, _)), Some(header)) => Some((true, stage, header)),
        _ => return Err(Refusal::ProgramInterface),
    };
    let stages = [Some((false, &lowered.vertex, entry.vs)), pixel];
    for (_, stage, header) in stages.iter().flatten() {
        if !header.complete { return Err(Refusal::HeaderChanged); }
        if header.user_end() != Some(stage.user_count) { return Err(Refusal::ProgramInterface); }
    }
    let location = entry.vs.instance.ok_or(Refusal::ProgramInterface)?;
    let word = match location {
        0 => None,
        location => Some(location.checked_sub(GS_USER_DATA).filter(|&k| k < 32).ok_or(Refusal::ProgramInterface)? as u8),
    };
    let vertex = &lowered.vertex;
    if vertex.base_instance.is_some() && vertex.base_instance != word { return Err(Refusal::ProgramInterface); }
    // Only a word the translation overwrites with each draw's own first instance, and the recipe never
    // reads on the CPU, may differ between the run's members.
    let covered = word.is_some_and(|k| vertex.base_instance == Some(k) && vertex.user_mask >> k & 1 == 0);
    if word.is_some() && !covered && run.starts_vary {
        cx.tally.instance_varies += 1;
        return Err(Refusal::ProgramInterface);
    }
    let root = [run.root as u32, (run.root >> 32) as u32];
    for (pixel, stage, header) in stages.into_iter().flatten() {
        let inst = if pixel { None } else { word };
        let root = if (0..stage.user_count).any(|k| Some(k) != inst) {
            let slot = store_client::root_slot(cx, header.root_user, stage.user_count)?;
            if inst.is_some_and(|k| k == slot || k == slot + 1) { return Err(Refusal::ProgramInterface); }
            Some((slot, root))
        } else {
            None
        };
        let user = UserWords { count: stage.user_count, root, instance: inst.map(|k| (k, run.start)) };
        evaluate_stage(cx, StageEval { stage, entry: header.entry, user }, values, 0, pixel)?;
    }
    Ok(())
}

/// A store-backed run's bindings: its SGPR blocks packed as `prepare_run` packs them, each descriptor
/// resolved from the words the recipe read, every binding checked against the program's own layout.
pub(super) fn prepare_saved(
    saved: &SavedRun, program: Program<'_>, resolver: &impl ResourceResolver, sgpr: &mut Vec<u32>,
    max_push: usize, ubo_align: u32, index: IndexBinding,
) -> Result<PreparedRun, NotOwned> {
    let interface = NotOwned::reason("program_interface");
    let sgpr_layout = NotOwned::reason("program_sgpr_layout");
    let layout_refused = NotOwned::reason("program_descriptor_layout");
    if saved.stages.first().is_none_or(|stage| stage.pixel) { return Err(interface); }
    // The pair has one pipeline layout: its stages share an interface.
    let uniform = program.plan.vertex.iface.is_uniform();
    let mut descriptors = Descriptors::new();
    let mut bases = [0; 2];
    for stage in &saved.stages {
        let i = usize::from(stage.pixel);
        let dwords = usize::from(stage.dwords);
        if stage.iface.is_uniform() != uniform
            || u32::from(stage.dwords) < rdna::translate::SGPR_DATA_USER
            || matches!(stage.iface, SgprIface::Push { pc } if usize::from(pc) != i * 4)
            || stage.words.len() != dwords
        {
            return Err(sgpr_layout);
        }
        let flags = if stage.pixel { vk::ShaderStageFlags::FRAGMENT } else { vk::ShaderStageFlags::VERTEX };
        let mut put = |descriptor: Descriptor| -> Result<(), NotOwned> {
            let kind = match descriptor {
                Descriptor::Sgpr(_, block) if block.uniform => vk::DescriptorType::UNIFORM_BUFFER,
                Descriptor::Sgpr(..) | Descriptor::Buffer(..) => vk::DescriptorType::STORAGE_BUFFER,
                Descriptor::Image(..) => vk::DescriptorType::SAMPLED_IMAGE,
                Descriptor::Sampler(..) => vk::DescriptorType::SAMPLER,
            };
            if !saved.layout.iter().any(|b| b.slot == descriptor.binding() && b.kind == kind.as_raw() as u32
                && b.count == 1 && b.stages == flags.as_raw())
            {
                return Err(layout_refused);
            }
            descriptors.push(descriptor, max_push)
        };
        let (start, end, block) = match stage.iface {
            SgprIface::Push { .. } => (sgpr.len(), sgpr.len() + dwords, SgprBlock::STORAGE),
            SgprIface::Uniform => {
                let start = sgpr.len().next_multiple_of((ubo_align as usize / 4).max(4));
                let block = SgprBlock { uniform: true, offset: start as u32 * 4, range: (u32::from(stage.dwords) * 4).next_multiple_of(16) };
                (start, start + dwords.next_multiple_of(4), block)
            }
        };
        if end > RING_BYTES / 4 { return Err(NotOwned::reason("sgpr_walk_capacity")); }
        sgpr.resize(end, 0);
        sgpr[start..start + dwords].copy_from_slice(&stage.words);
        put(Descriptor::Sgpr(stage.sgpr_binding, block))?;
        for resource in &stage.resources {
            // The walk has no writer ownership for a resource the program stores to.
            if resource.written { return Err(NotOwned::reason("resource_written")); }
            if resource.global == Some(true) { return Err(NotOwned::reason("resource_global")); }
            let (descriptor, info) = match resource.kind {
                Kind::Buffer => {
                    let words = <[u32; 4]>::try_from(resource.words.as_slice()).map_err(|_| interface)?;
                    let resolved = resolver.buffer(words)
                        .filter(|r| r.descriptor.buffer != vk::Buffer::null() && r.descriptor.range != 0)
                        .ok_or(NotOwned::reason("resolver_buffer"))?;
                    (Descriptor::Buffer(resource.binding, resolved.descriptor), resolved.info)
                }
                Kind::Image => {
                    let words = <[u32; 8]>::try_from(resource.words.as_slice()).map_err(|_| interface)?;
                    let resolved = resolver.image(words)
                        .filter(|r| r.descriptor.handle != vk::ImageView::null())
                        .ok_or(NotOwned::reason("resolver_image"))?;
                    (Descriptor::Image(resource.binding, resolved.descriptor), resolved.info)
                }
                Kind::Sampler { compare } => {
                    let words = <[u32; 4]>::try_from(resource.words.as_slice()).map_err(|_| interface)?;
                    let resolved = resolver.sampler(words, compare)
                        .filter(|r| r.descriptor != vk::Sampler::null())
                        .ok_or(NotOwned::reason("resolver_sampler"))?;
                    (Descriptor::Sampler(resource.binding, resolved.descriptor), resolved.info)
                }
            };
            put(descriptor)?;
            let at = usize::from(resource.info_dst);
            if at + INFO_DWORDS > dwords { return Err(sgpr_layout); }
            sgpr[start + at..start + at + INFO_DWORDS].copy_from_slice(&info);
        }
        if stage.info.iter().any(|&id| !stage.resources.iter().any(|resource| resource.resource == id)) {
            return Err(interface);
        }
        bases[i] = start as u32;
    }
    if descriptors.items().len() != saved.layout.len() { return Err(layout_refused); }
    Ok(PreparedRun::new(program.shaders, program.pipeline_layout, descriptors, bases, !uniform, index))
}

/// The live entry for a walk whose packets this recorder owns. Nothing calls it yet: until the
/// ownership transfer hands a walk over, its packets keep their existing owner, and recording here as
/// well would draw them twice. The typed walk and the resource resolver come from their owners. The
/// production path over the sealed native homes is `bridge::prepare` (and `bridge::record` once handed).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_owned(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10], window: Window, mode: Mode, caps: Capabilities,
    resolver: &impl ResourceResolver, sink: &mut impl Sink, scratch: &mut Scratch, upload: &mut impl Upload,
    counts: &mut ThreadCounts, order: Option<&mut dyn SettleSource>,
) -> Outcome {
    if !walk.family.fits() {
        return Outcome::OtherFamily;
    }
    let mut guest = Guest::new();
    let source = match StoreSource::seal(walk, &mut guest, order) {
        Ok(source) => source,
        Err(reason) => {
            counts.returned(reason, None);
            return Outcome::NotOwned(reason);
        }
    };
    record_selected(walk, table, window, mode, caps, &source, resolver, sink, scratch, upload, counts)
}

/// `record_owned` ordered by the native engine of the reader's queue (`native_order::LiveOrder` in the live
/// reader). Called only where `record_owned` may be: after the ownership transfer.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_native(
    walk: &NativeWalk<'_>, table: &[DefaultRow; 10], window: Window, mode: Mode, caps: Capabilities,
    resolver: &impl ResourceResolver, sink: &mut impl Sink, scratch: &mut Scratch, upload: &mut impl Upload,
    counts: &mut ThreadCounts, view: &dyn OrderView,
) -> Outcome {
    let mut order = NativeOrder::new(view);
    record_owned(walk, table, window, mode, caps, resolver, sink, scratch, upload, counts, Some(&mut order))
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::bindings::{ReadLog, Resolved};
    use super::super::bindings::tests::{ENTRY, Memory, ROOT, START, family_memory, family_user};
    use super::super::derive::NativeSpec;
    use super::super::plan::family;
    use super::super::shaders::GraphicsShaders;
    use super::super::store_client::SettleEpoch;
    use ash::vk::Handle;

    const TABLE: u64 = 0x50_0000;
    const SLOTS: u64 = 0x50_0100;
    const INSTANCE: u32 = GS_USER_DATA + 2;

    struct Order(Settled);

    impl SettleSource for Order {
        fn settle_epoch(&mut self) -> SettleEpoch { SettleEpoch::new(1) }

        fn settled(&mut self, _log: &ReadLog, _span: SpanKind, _epoch: &SettleEpoch) -> Settled { self.0 }
    }

    fn header() -> PacketHeader {
        PacketHeader {
            entry: ENTRY, root_user: TABLE, pair_count: 0, pairs_matched: 0, hash: 1, complete: true,
            instance: Some(INSTANCE), wave: Some(64), inputs: None, colors: None, early: None,
            user_end_plus_one: std::num::NonZeroU8::new(4),
        }
    }

    fn facts() -> Facts {
        Facts { vs_hash: 0x42, ps_hash: 0, vs_wave: Some(64), instance: Some(INSTANCE), ps: None }
    }

    fn shape() -> ProgramShape {
        ProgramShape { vs_hash: 0x42, ps_hash: 0, spec: NativeSpec { vs_wave_size: 64, ps: None, instance_location: INSTANCE } }
    }

    fn entry(handle: u16) -> Entry {
        let shaders = GraphicsShaders { vertex: vk::ShaderEXT::from_raw(1), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() };
        Entry {
            facts: facts(), handle,
            objects: PreparedObjects::plain(shaders, vk::DescriptorSetLayout::from_raw(2), vk::PipelineLayout::from_raw(3), 0, true, true),
            lowered: Box::leak(Box::new(family::lowered())), layout: &[], vs: header(), ps: None,
        }
    }

    /// The family fixture's memory and the vertex stage's direct-slot table: the root at user word 0.
    fn walk_memory() -> Memory {
        let mut memory = family_memory();
        memory.put64(TABLE, SLOTS);
        memory.put16(SLOTS + 2, 0);
        memory
    }

    fn input() -> SavedInput {
        SavedInput { root: ROOT, start: START, starts_vary: false }
    }

    #[test]
    fn a_store_pair_serves_only_the_exact_shape() {
        let mut memory = walk_memory();
        let source = StoreSource::from_entries(vec![entry(7)], &mut memory, None);
        let program = source.lookup(shape()).expect("the exact shape");
        assert_eq!(program.shaders.vertex, vk::ShaderEXT::from_raw(1));
        assert!(program.plan.pixel.is_none());
        assert_eq!(program.plan.vertex.dwords, family::lowered().vertex.dwords);
        let changes: [(fn(&mut ProgramShape), &str); 4] = [
            (|s| s.vs_hash = 0x43, "stage.vertex.content_hash"),
            (|s| s.ps_hash = 0x44, "stage.pixel.content_hash"),
            (|s| s.spec.vs_wave_size = 32, "spec.vertex.wave_size"),
            (|s| s.spec.instance_location = GS_USER_DATA + 3, "spec.vertex.instance_location"),
        ];
        for (change, field) in changes {
            let mut key = shape();
            change(&mut key);
            assert!(source.lookup(key).is_none(), "{field}");
            assert_eq!(source.refused().map(|r| r.field), Some(field));
        }
    }

    #[test]
    fn a_shape_on_two_pairs_or_a_missing_pixel_stage_is_refused() {
        let mut memory = walk_memory();
        let source = StoreSource::from_entries(vec![entry(7), entry(8)], &mut memory, None);
        assert!(source.lookup(shape()).is_none());
        assert_eq!(source.refused().map(|r| r.field), Some("program_shape_ambiguous"));
        let mut memory = walk_memory();
        let mut pixel = entry(7);
        pixel.facts.ps = Some(PixelFacts { wave: Some(64), inputs: Some(0), colors: Some([0; 8]), early: Some(false) });
        let source = StoreSource::from_entries(vec![pixel], &mut memory, None);
        assert!(source.lookup(shape()).is_none());
        assert_eq!(source.refused().map(|r| r.field), Some("stage.pixel"));
    }

    #[test]
    fn a_proven_run_takes_the_recipe_values_of_the_walk_root() {
        let lowered = family::lowered();
        let expected = {
            let mut memory = walk_memory();
            let mut words = PartWords::default();
            let mut tally = Tally::default();
            let PartWords { values, reads } = &mut words;
            let mut cx = Cx { mem: &mut memory, log: reads, tally: &mut tally };
            evaluate_stage(&mut cx, StageEval { stage: &lowered.vertex, entry: ENTRY, user: family_user() }, values, 0, false).unwrap();
            words
        };
        let mut memory = walk_memory();
        let mut order = Order(Settled::Proven);
        let source = StoreSource::from_entries(vec![entry(7)], &mut memory, Some(&mut order));
        let mut out = SavedRun::default();
        assert_eq!(source.saved_run(shape(), input(), &mut out), Some(Ok(())));
        assert_eq!(out.stages.len(), 1);
        assert_eq!(out.stages[0].words.as_slice(), expected.sgpr(0, false).unwrap());
        assert_eq!(out.stages[0].resources.len(), lowered.vertex.resources.len());
        for (i, resource) in out.stages[0].resources.iter().enumerate() {
            assert_eq!(Some((resource.resource, resource.words.as_slice())), expected.descriptor(0, false, i));
        }
    }

    #[test]
    fn the_native_order_serves_a_quiet_run_and_keeps_a_pending_one_refused() {
        use super::super::native_order::{cause, tests::View};
        let run = |view: &View| {
            let mut memory = walk_memory();
            let mut order = NativeOrder::new(view);
            let source = StoreSource::from_entries(vec![entry(7)], &mut memory, Some(&mut order));
            let mut out = SavedRun::default();
            source.saved_run(shape(), input(), &mut out).unwrap().map(|()| out.stages.len()).map_err(|r| (r.field, r.trace))
        };
        assert_eq!(run(&View::default()), Ok(1));
        // The direct-slot table pointer the run reads has a writer on another queue that is not done.
        let view = View::default();
        {
            let mut s = view.0.borrow_mut();
            s.writers = vec![(TABLE, TABLE + 8, 2, 7)];
            s.done[2] = 6;
        }
        assert_eq!(run(&view), Err(("order_unproven", cause::WRITER_PENDING)));
        // The reader's own queue never waits on itself.
        view.0.borrow_mut().writers = vec![(TABLE, TABLE + 8, 0, 3)];
        assert_eq!(run(&view), Err(("order_unproven", cause::OWN_QUEUE_PENDING)));
        // A write that lands after the epoch and retires before the settle.
        let view = View::default();
        view.0.borrow_mut().touched = vec![(TABLE, TABLE + 1)];
        assert_eq!(run(&view), Err(("order_unproven", cause::RANGE_MOVED)));
    }

    #[test]
    fn an_unproven_or_changed_read_keeps_the_run_refused() {
        let run = |memory: &mut Memory, order: Option<&mut dyn SettleSource>| {
            let source = StoreSource::from_entries(vec![entry(7)], memory, order);
            source.saved_run(shape(), input(), &mut SavedRun::default()).unwrap().err().map(|r| (r.field, r.trace))
        };
        // No settled source: production today.
        assert_eq!(run(&mut walk_memory(), None), Some(("order_unproven", "order_unproven")));
        let mut order = Order(Settled::Unknown("pending_writer"));
        assert_eq!(run(&mut walk_memory(), Some(&mut order)), Some(("order_unproven", "pending_writer")));
        // A byte the root pointer read changes after the last read: the reread sees it.
        let mut proven = walk_memory();
        let mut order = Order(Settled::Proven);
        assert_eq!(run(&mut proven, Some(&mut order)), None);
        let reads = proven.copies / 2;
        let mut changed = walk_memory();
        changed.flip = Some((reads, ROOT));
        let mut order = Order(Settled::Proven);
        assert_eq!(run(&mut changed, Some(&mut order)), Some(("bind_reread_differs", "bind_reread_differs")));
        // A stage without a root semantic, and a header whose user range is not the stage's.
        let mut no_root = walk_memory();
        no_root.put16(SLOTS + 2, 0xffff);
        let mut order = Order(Settled::Proven);
        assert_eq!(run(&mut no_root, Some(&mut order)).map(|r| r.0), Some(Refusal::Root.name()));
        let mut memory = walk_memory();
        let mut short = entry(7);
        short.vs.user_end_plus_one = std::num::NonZeroU8::new(3);
        let source = StoreSource::from_entries(vec![short], &mut memory, None);
        let result = source.saved_run(shape(), input(), &mut SavedRun::default()).unwrap();
        assert_eq!(result.err().map(|r| r.field), Some("program_interface"));
    }

    // Storage buffer (7) bindings of the vertex stage (1).
    static LAYOUT: [Binding; 2] = [
        Binding { slot: 0, kind: 7, count: 1, stages: 1 },
        Binding { slot: 1, kind: 7, count: 1, stages: 1 },
    ];
    static LAYOUT_WITHOUT_BUFFER: [Binding; 1] = [Binding { slot: 0, kind: 7, count: 1, stages: 1 }];
    const VSHARP: [u32; 4] = [1, 2, 3, 4];

    struct Buffers;

    impl ResourceResolver for Buffers {
        fn buffer(&self, vsharp: [u32; 4]) -> Option<Resolved<vk::DescriptorBufferInfo>> {
            (vsharp == VSHARP).then(|| Resolved {
                descriptor: vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(5), offset: 0, range: 64 },
                info: [0xaa; INFO_DWORDS],
            })
        }
    }

    fn dwords() -> usize {
        rdna::translate::SGPR_DATA_USER as usize + INFO_DWORDS
    }

    fn saved() -> SavedRun {
        let dwords = dwords();
        SavedRun {
            stages: vec![SavedStage {
                pixel: false, iface: SgprIface::Push { pc: 0 }, sgpr_binding: 0, dwords: dwords as u16,
                words: (0..dwords as u32).map(|i| 0x100 + i).collect(),
                resources: vec![SavedResource {
                    resource: 0, kind: Kind::Buffer, binding: 1, info_dst: rdna::translate::SGPR_DATA_USER as u16,
                    written: false, global: Some(false), words: VSHARP.to_vec(),
                }],
                info: vec![0],
            }],
            layout: &LAYOUT,
        }
    }

    fn prepare(saved: &SavedRun, sgpr: &mut Vec<u32>) -> Result<PreparedRun, NotOwned> {
        let shaders = GraphicsShaders { vertex: vk::ShaderEXT::from_raw(1), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() };
        let program = Program {
            shaders, set_layout: vk::DescriptorSetLayout::from_raw(2), pipeline_layout: vk::PipelineLayout::from_raw(3),
            plan: ProgramPlan {
                vertex: StagePlan { code_hash: 0, dwords: dwords() as u16, iface: SgprIface::Push { pc: 0 }, sgpr_binding: 0, words: &[], resources: &[] },
                pixel: None, empty_vertex_input: true, reads_draw_index: false,
            },
        };
        let index = IndexBinding { buffer: vk::Buffer::from_raw(9), offset: 0, format: vk::IndexType::UINT16 };
        prepare_saved(saved, program, &Buffers, sgpr, 16, 64, index)
    }

    #[test]
    fn saved_words_bind_the_resolved_buffer_and_its_info() {
        let mut sgpr = Vec::new();
        assert!(prepare(&saved(), &mut sgpr).is_ok());
        let user = rdna::translate::SGPR_DATA_USER as usize;
        let mut expected: Vec<u32> = (0..dwords() as u32).map(|i| 0x100 + i).collect();
        expected[user..user + INFO_DWORDS].fill(0xaa);
        assert_eq!(sgpr, expected);
    }

    #[test]
    fn saved_words_refuse_a_missing_resource_layout_or_interface() {
        let refuse = |change: fn(&mut SavedRun)| {
            let mut saved = saved();
            change(&mut saved);
            prepare(&saved, &mut Vec::new()).err().map(|r| r.field)
        };
        assert_eq!(refuse(|s| s.stages[0].resources[0].words = vec![9; 4]), Some("resolver_buffer"));
        assert_eq!(refuse(|s| s.layout = &LAYOUT_WITHOUT_BUFFER), Some("program_descriptor_layout"));
        assert_eq!(refuse(|s| s.stages[0].resources[0].written = true), Some("resource_written"));
        assert_eq!(refuse(|s| s.stages[0].info = vec![3]), Some("program_interface"));
        assert_eq!(refuse(|s| s.stages[0].iface = SgprIface::Push { pc: 4 }), Some("program_sgpr_layout"));
        assert_eq!(refuse(|s| s.stages[0].resources[0].words = vec![1, 2, 3]), Some("program_interface"));
    }
}
