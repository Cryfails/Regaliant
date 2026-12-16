//! The executor's draws (stage 3, docs/NATIVE-DESIGN.md 7a): graphics
//! pipelines of a native vertex (NGG) and pixel module, baked as the
//! translated renderer bakes its own (colour and depth formats, blending,
//! write masks, the topology's class, depth clamp) with the rest of the state
//! dynamic, set per draw from the title's registers (the caller's); draws
//! recorded inside dynamic rendering over the executor's images in GENERAL
//! layout, the index buffer and its records read from the mirror and the
//! record ring.

use super::defer::Cmds;
use super::{vkr, Exec};
use ash::vk;

/// What a graphics pipeline bakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GfxDesc {
    pub colors: [vk::Format; 8],
    pub depth: vk::Format,
    /// CB_BLENDn_CONTROL of each target, and its write mask (RGBA bits).
    pub blend: [u32; 8],
    pub masks: [u8; 8],
    /// 0 points, 1 lines, 2 triangles.
    pub topology_class: u8,
    pub depth_clamp: bool,
    /// A rect list: each triangle's three corners make a rectangle (a
    /// geometry stage, `rdna::translate::gs::rect_list_gs`, as main's).
    pub rect: bool,
}

pub struct GfxPipe {
    /// Final link only, and whether both shader stages were resident or restored.
    pub link: Option<(std::time::Duration, bool)>,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    /// Its layouts are the libraries' shared ones (`GfxLibs`), not its own: linked from them.
    pub shared: bool,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// The translations' and the driver's time to make it, and the translations' alone.
    pub made_in: std::time::Duration,
    pub translated_in: std::time::Duration,
    /// Its stores mark their dwords (`Pipe::marked`), and the marked modules' blocks when they
    /// were too big (`super::MARKED_BLOCKS_MAX`).
    pub marked: bool,
    pub heavy: usize,
}

/// A draw's dynamic state.
#[derive(Clone, Copy, Debug)]
pub struct DynState {
    pub viewport: vk::Viewport,
    pub scissor: vk::Rect2D,
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    pub topology: vk::PrimitiveTopology,
    pub restart: bool,
    pub z_test: bool,
    pub z_write: bool,
    pub z_op: vk::CompareOp,
    pub s_test: bool,
    /// Front and back: (fail, pass, depth fail, compare), reference, compare
    /// mask, write mask.
    pub stencil: [(vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp, u32, u32, u32); 2],
    /// Depth bias (constant, clamp, slope) when enabled.
    pub bias: Option<(f32, f32, f32)>,
    pub blend_constants: [f32; 4],
}

/// A draw's attachments: colour views by slot (with their format), the
/// depth view, and the render area.
pub struct Targets {
    pub colors: [Option<vk::ImageView>; 8],
    pub depth: Option<(vk::ImageView, bool)>,
    pub extent: (u32, u32),
    /// A DB_RENDER_CONTROL clear: the aspects, depth and stencil values,
    /// cleared over the draw's scissor (with no colour target, nothing else
    /// is drawn).
    pub ds_clear: Option<(vk::ImageAspectFlags, f32, u32)>,
}

#[derive(Clone, Copy, Debug)]
pub enum DrawArgs {
    Direct { count: u32, instances: u32, first_vertex: u32, first_instance: u32 },
    /// Indices at this guest address (in the mirror), the title's index buffer `index_bytes` long
    /// (INDEX_BUFFER_SIZE: past it its GPU reads index 0).
    Indexed { count: u32, instances: u32, index: u64, ty: vk::IndexType, base_vertex: i32, first_instance: u32, index_bytes: u64 },
    /// Up to `max` records of `stride` bytes at `args` (the count at
    /// `count` when given), indexed from `index` when given (its address, type and the index
    /// buffer's bytes); all in the mirror.
    Indirect { args: u64, max: u32, stride: u32, count: Option<u64>, index: Option<(u64, vk::IndexType, u64)> },
}

fn blend_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match f & 0x1F {
        0 => B::ZERO,
        1 => B::ONE,
        2 => B::SRC_COLOR,
        3 => B::ONE_MINUS_SRC_COLOR,
        4 => B::SRC_ALPHA,
        5 => B::ONE_MINUS_SRC_ALPHA,
        6 => B::DST_ALPHA,
        7 => B::ONE_MINUS_DST_ALPHA,
        8 => B::DST_COLOR,
        9 => B::ONE_MINUS_DST_COLOR,
        10 => B::SRC_ALPHA_SATURATE,
        13 => B::CONSTANT_COLOR,
        14 => B::ONE_MINUS_CONSTANT_COLOR,
        15 => B::SRC1_COLOR,
        16 => B::ONE_MINUS_SRC1_COLOR,
        17 => B::SRC1_ALPHA,
        18 => B::ONE_MINUS_SRC1_ALPHA,
        19 => B::CONSTANT_ALPHA,
        20 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ONE,
    }
}

fn blend_op(f: u32) -> vk::BlendOp {
    match f & 7 {
        0 => vk::BlendOp::ADD,
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::MIN,
        3 => vk::BlendOp::MAX,
        4 => vk::BlendOp::REVERSE_SUBTRACT,
        _ => vk::BlendOp::ADD,
    }
}

/// `DS_NATIVE_EXEC_BATCH=0`: every draw recorded at once in a rendering instance of its own
/// (`Exec::draw_alone`), its records' copies and guard pass before it, as before 2026-11-30.
fn batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_BATCH").ok().as_deref() != Some("0"))
}

/// A draw's call as recorded: offsets in the mirror (and the guard's scratch for indirect records).
#[derive(Clone, Copy)]
enum Call {
    Direct { count: u32, instances: u32, first_vertex: u32, first_instance: u32 },
    Indexed { count: u32, instances: u32, index: u64, ty: vk::IndexType, base_vertex: i32, first_instance: u32, index_bytes: u64 },
    Indirect { buf: vk::Buffer, off: u64, max: u32, stride: u32, count: Option<u64>, index: Option<(u64, vk::IndexType, u64)> },
}

/// A draw kept in a batch until it is recorded (`Exec::record_draw`).
pub(super) struct BatchDraw {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    push: [u8; 8],
    state: DynState,
    ds_clear: Option<(vk::ImageAspectFlags, f32, u32)>,
    clear_only: bool,
    call: Call,
    /// Its checkpoint's marker (`Exec::checkpoint`), set after it is kept.
    pub(super) marker: Option<u64>,
    /// Its program for the GPU profile (`Exec::gmark`), set after it is kept.
    pub(super) hash: u64,
}

/// Draws with the same targets kept for one rendering instance (`Exec::batch`): the copies of
/// their records' loads from the mirror and their indirect records' guard passes are recorded
/// before it with one barrier, instead of a rendering instance, a copy or a guard pass and a
/// barrier each. A draw joins only with no barrier due and none of the batch's draws writing
/// memory: the mirror the copies and guard passes read is then as each draw would have read it.
/// The batches' vectors the recording worker gave back, emptied (`give_back`), for the executor's
/// next batches (`Exec::batch_spare`): at most `BATCH_BACK_MAX` kept.
type Spare = (Vec<vk::BufferCopy>, Vec<super::guard::GuardJob>, Vec<BatchDraw>);
static BATCH_BACK: std::sync::Mutex<Vec<Spare>> = std::sync::Mutex::new(Vec::new());
const BATCH_BACK_MAX: usize = 16;

/// A batch the recording worker recorded: its vectors emptied and given back (`BATCH_BACK`). Made
/// for every batch and dropped on the worker, a batch's draws were reallocated draw by draw
/// (`RawVec::grow_one`, ~0.75% of the executor's thread at the main walk's heaviest spot, pf2
/// -022447) and freed across threads.
pub(super) fn give_back(b: Batch) {
    let Batch { mut copies, mut guards, mut draws, .. } = b;
    copies.clear();
    guards.clear();
    draws.clear();
    let mut g = BATCH_BACK.lock().unwrap_or_else(|e| e.into_inner());
    if g.len() < BATCH_BACK_MAX {
        g.push((copies, guards, draws));
    }
}

pub(super) struct Batch {
    key: super::PassKey,
    colors: [Option<vk::ImageView>; 8],
    depth: Option<(vk::ImageView, bool)>,
    extent: (u32, u32),
    copies: Vec<vk::BufferCopy>,
    guards: Vec<super::guard::GuardJob>,
    pub(super) draws: Vec<BatchDraw>,
    writes: bool,
    /// `Exec::draw_join` of its draws: all that write may share it, the spans of what they read
    /// and of what they write.
    jok: bool,
    rspan: Option<(u64, u64)>,
    wspan: Option<(u64, u64)>,
}

/// `DS_NATIVE_EXEC_JOIN_WRITES=0`: a draw that writes memory ends its batch of draws, as before
/// 2026-11-30. Otherwise a draw joins a batch whose draws write memory when it reads none of what
/// they write, writes none of what they read, and it and they write no image and no buffer they
/// also read but by atomics (`Exec::draw_join`): ~735 of ~870 rendering instances a heavy flip
/// were begun after such draws (run -034113), each with its own copies and guard passes.
fn join_writes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_EXEC_JOIN_WRITES").ok().as_deref() != Some("0"))
}

/// Batches of writing draws not joined (`draw`): the join off, the batch's writing draws not
/// joinable, the draw not joinable, it reads what they write, it writes what they read; and an
/// example of each.
pub static JOIN_WHY: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
pub static JOIN_EXAMPLE: std::sync::Mutex<[String; 5]> = std::sync::Mutex::new([String::new(), String::new(), String::new(), String::new(), String::new()]);

fn spans_meet(a: Option<(u64, u64)>, b: Option<(u64, u64)>) -> bool {
    matches!((a, b), (Some((a0, a1)), Some((b0, b1))) if a0 < b1 && b0 < a1)
}

fn span_union(a: Option<(u64, u64)>, b: Option<(u64, u64)>) -> Option<(u64, u64)> {
    match (a, b) {
        (Some((a0, a1)), Some((b0, b1))) => Some((a0.min(b0), a1.max(b1))),
        (x, None) | (None, x) => x,
    }
}

/// `DS_NATIVE_SHARED_SETS=0`: each linked graphics pipeline with a descriptor pool and set of its
/// own, as before 2026-12-07 (`Exec::shared_set`).
pub fn shared_sets_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_SHARED_SETS").ok().as_deref() != Some("0"))
}

/// The state every graphics pipeline takes from the draw (`DynState`, set per draw).
/// Draws' pipelines linked from their stages' libraries (`GfxLibs`, NATIVE-DESIGN.md 9 step 4),
/// the preparation's: the default since 2026-12-06 (their GPU time a flip the same as whole
/// pipelines' where the views matched, 15.2 ms both, runs -002902/-003142/-003411/-003649; whole
/// pipelines are not prepared, a new player's compiled at their first draw). `DS_NATIVE_GPL=0`:
/// whole pipelines a pair and state, as before (the device without pipeline libraries too).
pub fn gpl_in_play() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GPL").ok().as_deref() != Some("0"))
}

const GFX_DYNS: [vk::DynamicState; 20] = [
    vk::DynamicState::VIEWPORT,
    vk::DynamicState::SCISSOR,
    vk::DynamicState::LINE_WIDTH,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
    vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
];

fn topology_of(class: u8) -> vk::PrimitiveTopology {
    match class {
        0 => vk::PrimitiveTopology::POINT_LIST,
        1 => vk::PrimitiveTopology::LINE_LIST,
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

/// The colour targets' blend states `d` bakes (CB_BLENDn_CONTROL and the write masks).
fn blend_states(d: &GfxDesc) -> Vec<vk::PipelineColorBlendAttachmentState> {
    let n = d.colors.iter().rposition(|&f| f != vk::Format::UNDEFINED).map(|i| i + 1).unwrap_or(0);
    (0..n)
        .map(|i| {
            let b = d.blend[i];
            let enable = b & (1 << 30) != 0 && d.colors[i] != vk::Format::UNDEFINED;
            let sep = b & (1 << 29) != 0;
            let (cs, cf, cd) = (b & 0x1F, (b >> 5) & 7, (b >> 8) & 0x1F);
            let (asrc, af, ad) = if sep { ((b >> 16) & 0x1F, (b >> 21) & 7, (b >> 24) & 0x1F) } else { (cs, cf, cd) };
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(enable)
                .src_color_blend_factor(blend_factor(cs))
                .dst_color_blend_factor(blend_factor(cd))
                .color_blend_op(blend_op(cf))
                .src_alpha_blend_factor(blend_factor(asrc))
                .dst_alpha_blend_factor(blend_factor(ad))
                .alpha_blend_op(blend_op(af))
                .color_write_mask(vk::ColorComponentFlags::from_raw(d.masks[i] as u32))
        })
        .collect()
}

/// A module of `code` (`DS_NATIVE_COLD=1`: unique to the boot, `gpu::cold`).
fn stage_module(dev: &ash::Device, code: &[u32]) -> Result<vk::ShaderModule, String> {
    let code = crate::gpu::cold_code(code);
    vkr(unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }, "shader module")
}

fn create_one(dev: &ash::Device, cache: vk::PipelineCache, info: vk::GraphicsPipelineCreateInfo) -> Result<vk::Pipeline, vk::Result> {
    crate::gpu::driver_call(3, || unsafe { dev.create_graphics_pipelines(cache, &[info], None) }).map(|v| v[0]).map_err(|(_, e)| e)
}

/// Set 0's bindings a stage may take in the libraries' shared layout, from its base: the vertex
/// stage's from 0, the pixel stage's from `GFX_PS_BASE` (`PsState::apply`'s `binding_base`).
const GFX_STAGE_BINDINGS: u32 = 16;
const GFX_PS_BASE: u32 = 32;

/// Graphics pipelines by stage (VK_EXT_graphics_pipeline_library with fast linking,
/// NATIVE-DESIGN.md 9 step 4): each vertex stage (with a rect list's geometry stage) and each
/// pixel stage made once as a library through the pipeline store, the vertex input and fragment
/// output interfaces as small libraries of their own, and a draw's pipeline linked from the four
/// without a compile. The pixel stage's inputs are read at the vertex stage's parameters by their
/// semantics (the title's own mapping, the same parameter for a semantic in every vertex program
/// of the library, NATIVE-FINDINGS.md 2026-12-05), so any pair links. Every library and linked
/// pipeline takes one layout: set 0 with each stage's bindings from its own base, each a storage
/// buffer; the heap; the push constants. The libraries live as long as the device.
/// `DS_NATIVE_GPL=0`: whole pipelines a pair and state, as before 2026-12-05.
pub struct GfxLibs {
    pub set_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    #[allow(clippy::type_complexity)]
    libs: std::sync::Mutex<std::collections::HashMap<(u8, u64), std::sync::Arc<std::sync::OnceLock<Result<vk::Pipeline, String>>>>>,
    /// By kind (vertex input, vertex stage, pixel stage, fragment output): made, and their time
    /// in ns; links, their time and the longest; pairs made whole instead.
    made: [std::sync::atomic::AtomicU64; 4],
    made_ns: [std::sync::atomic::AtomicU64; 4],
    links: std::sync::atomic::AtomicU64,
    link_ns: std::sync::atomic::AtomicU64,
    link_max_ns: std::sync::atomic::AtomicU64,
    refused: std::sync::atomic::AtomicU64,
    notes: std::sync::Mutex<Vec<String>>,
    /// AMD's driver reads a library's shader modules again as a pipeline is linked from it, on a
    /// thread of its own too (26.10.2: freed as Vulkan allows, the first links crashed it at
    /// amdvlk64+0x21c4b42 and +0x1ba6e5, the white screen of RX 6000 cards; the player's driver
    /// run here without the card, 2026-12-16): the modules of the libraries kept live as long as
    /// they do there.
    modules: Option<std::sync::Mutex<Vec<vk::ShaderModule>>>,
}

fn lib_index(kind: u8) -> usize {
    match kind {
        b'i' => 0,
        b'v' => 1,
        b'f' => 2,
        _ => 3,
    }
}

/// The locations a rect list's geometry stage outputs in a pipeline linked from libraries beside
/// the vertex stage's own, zeros where it writes none: 0-15, so that the one library of a vertex
/// stage serves every pixel stage reading there and the preparation makes it without knowing the
/// pixel stage (`prepare_vertex`). Pixel stages read past their vertex stage's outputs where the
/// engine draws with the registers' default inputs (input n at parameter n): 8 vertex stages'
/// geometry stages made at their first use in the main walk with the exact locations (run
/// -152237). With up to 32 locations a stage outputs at most 128 components (the desktop
/// devices' limit); a pixel stage reading past these gets its own, made at its first use.
pub const RECT_PAD: u32 = 0xFFFF;

/// The output locations of a rect list's geometry stage linked to a pixel stage reading `ps_in`.
fn rect_out(param_mask: u32, ps_in: u32) -> u32 {
    if ps_in & !(param_mask | RECT_PAD) == 0 {
        param_mask | RECT_PAD
    } else {
        param_mask | ps_in
    }
}

impl GfxLibs {
    pub fn new(device: &ash::Device, heap_layout: vk::DescriptorSetLayout, keep_modules: bool) -> Result<GfxLibs, String> {
        let b0: Vec<vk::DescriptorSetLayoutBinding> = (0..GFX_STAGE_BINDINGS).chain(GFX_PS_BASE..GFX_PS_BASE + GFX_STAGE_BINDINGS).map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::ALL)).collect();
        let set_layout = vkr(unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b0), None) }, "the libraries' set 0 layout")?;
        let sets = [set_layout, heap_layout];
        let pc = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: crate::gpu::PUSH_BYTES }];
        let layout = match vkr(unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc), None) }, "the libraries' layout") {
            Ok(l) => l,
            Err(e) => {
                unsafe { device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(e);
            }
        };
        Ok(GfxLibs {
            set_layout,
            layout,
            libs: Default::default(),
            made: Default::default(),
            made_ns: Default::default(),
            links: Default::default(),
            link_ns: Default::default(),
            link_max_ns: Default::default(),
            refused: Default::default(),
            notes: Default::default(),
            modules: keep_modules.then(Default::default),
        })
    }

    /// The modules of a library just made: freed, or kept where the driver needs them at a link
    /// (`modules`; `linked`: the library is kept to link from).
    fn modules_done(&self, dev: &ash::Device, linked: bool, ms: impl Iterator<Item = vk::ShaderModule>) {
        match &self.modules {
            Some(k) if linked => k.lock().unwrap_or_else(|e| e.into_inner()).extend(ms),
            _ => ms.for_each(|m| unsafe { dev.destroy_shader_module(m, None) }),
        }
    }

    /// Whether a stage's bindings fit the shared layout from `base`.
    fn stage_fits(bindings: &[rdna::translate::Binding], base: u32) -> bool {
        use rdna::translate::BindingKind as K;
        bindings.iter().all(|b| match b.kind {
            K::Address(_) => true,
            K::SgprData | K::Buffer(_) | K::Gds | K::Debug | K::Watchdog | K::LodStats | K::Marks => (base..base + GFX_STAGE_BINDINGS).contains(&b.binding),
            _ => false,
        })
    }

    /// The library of `kind` and `key`, made by `make` at its first use (another thread asking
    /// for it meanwhile waits for that one).
    fn lib(&self, kind: u8, key: u64, make: &dyn Fn() -> Result<vk::Pipeline, String>) -> Result<vk::Pipeline, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let cell = self.libs.lock().unwrap_or_else(|e| e.into_inner()).entry((kind, key)).or_default().clone();
        cell.get_or_init(|| {
            let t = std::time::Instant::now();
            let r = make();
            let i = lib_index(kind);
            self.made[i].fetch_add(1, Relaxed);
            self.made_ns[i].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            r
        })
        .clone()
    }

    fn refuse(&self, why: String) {
        self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut n = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        if n.len() < 8 {
            n.push(format!("graphics by stage: a pair made whole instead: {why}"));
        }
    }

    /// A pipeline of `kind`'s library through the store (keyed by `key`), else the cache.
    fn through(f: &super::PipeFactory, kind: u8, key: u64, info: vk::GraphicsPipelineCreateInfo) -> Result<(vk::Pipeline, bool), String> {
        let dev = &f.device;
        let r = match &f.store {
            Some(s) => s
                .make(dev, kind as char, key, &|cache, flags| {
                    let mut i = info;
                    i.flags = flags | vk::PipelineCreateFlags::LIBRARY_KHR;
                    create_one(dev, cache, i)
                })
                .map(|(p, made)| (p, made == crate::store::Made::Stored)),
            None => create_one(dev, f.pcache, info).map(|p| (p, false)),
        };
        r.map_err(|e| format!("library {}: {e:?}", kind as char))
    }

    // A resident library skips the closure entirely. Attribute a driver compile
    // only to the builder that did it, even with concurrent preparation.
    fn stage(&self, kind: u8, key: u64, make: impl Fn() -> Result<(vk::Pipeline, bool), String>) -> Result<(vk::Pipeline, bool), String> {
        let warm = std::cell::Cell::new(true);
        let p = self.lib(kind, key, &|| {
            let (p, stored) = make()?;
            warm.set(stored);
            Ok(p)
        })?;
        Ok((p, warm.get()))
    }

    /// The vertex stage's library (with a rect list's geometry stage), made at its first use.
    /// `ps_in`: the pixel stage's input locations (`Output::in_mask`), which a rect list's
    /// geometry stage outputs too, zeros where the vertex stage writes none, as the whole
    /// pipeline's does (`build_gfx`): `rect_out`. With the vertex stage's alone, a pixel stage
    /// reading a location it does not write read an undefined value: the validation layer's
    /// VUID-RuntimeSpirv-OpEntryPoint-08743, 1,000 to 1,999 times in a walk (run -141706).
    pub fn vertex(&self, f: &super::PipeFactory, vo: &rdna::translate::Output, rect: bool, depth_clamp: bool, ps_in: u32) -> Result<vk::Pipeline, String> {
        self.vertex_stage(f, vo, rect, depth_clamp, ps_in).map(|(p, _)| p)
    }

    fn vertex_stage(&self, f: &super::PipeFactory, vo: &rdna::translate::Output, rect: bool, depth_clamp: bool, ps_in: u32) -> Result<(vk::Pipeline, bool), String> {
        let gs = rect.then(|| rdna::translate::gs::rect_list_gs(vo.param_mask, rect_out(vo.param_mask, ps_in)));
        let key = Self::vertex_key(vo, gs.as_deref(), depth_clamp);
        self.stage(b'v', key, || self.make_vertex(f, vo, gs.as_deref(), depth_clamp, key, true))
    }

    /// The preparation's (`libprep`): the vertex stage's library made into the store, not kept;
    /// a rect list's with the geometry stage every pixel stage reading inside `RECT_PAD` links to.
    pub fn prepare_vertex(&self, f: &super::PipeFactory, vo: &rdna::translate::Output, rect: bool, depth_clamp: bool) -> Result<(), String> {
        let gs = rect.then(|| rdna::translate::gs::rect_list_gs(vo.param_mask, rect_out(vo.param_mask, 0)));
        let key = Self::vertex_key(vo, gs.as_deref(), depth_clamp);
        let (p, _) = self.make_vertex(f, vo, gs.as_deref(), depth_clamp, key, false)?;
        unsafe { f.device.destroy_pipeline(p, None) };
        Ok(())
    }

    fn vertex_key(vo: &rdna::translate::Output, gs: Option<&[u32]>, depth_clamp: bool) -> u64 {
        let mut k = crate::store::Key::new(b"v1");
        k.words(&vo.spirv);
        match gs {
            Some(g) => k.words(g),
            None => k.u64(0),
        }
        k.u64(depth_clamp as u64);
        k.get()
    }

    fn make_vertex(&self, f: &super::PipeFactory, vo: &rdna::translate::Output, gs: Option<&[u32]>, depth_clamp: bool, key: u64, linked: bool) -> Result<(vk::Pipeline, bool), String> {
        let dev = &f.device;
        {
            let vm = stage_module(dev, &vo.spirv)?;
            let gm = match gs.map(|g| stage_module(dev, g)).transpose() {
                Ok(m) => m,
                Err(e) => {
                    unsafe { dev.destroy_shader_module(vm, None) };
                    return Err(e);
                }
            };
            let mut stages = vec![crate::gpu::stage_info(vk::ShaderStageFlags::VERTEX, vm)];
            if let Some(m) = gm {
                stages.push(crate::gpu::stage_info(vk::ShaderStageFlags::GEOMETRY, m));
            }
            let vps = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().depth_clamp_enable(depth_clamp).polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&GFX_DYNS);
            let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
            let info = vk::GraphicsPipelineCreateInfo::default().flags(vk::PipelineCreateFlags::LIBRARY_KHR).stages(&stages).viewport_state(&vps).rasterization_state(&rs).dynamic_state(&dy).layout(self.layout).push_next(&mut lib);
            let r = Self::through(f, b'v', key, info);
            self.modules_done(dev, linked && r.is_ok(), std::iter::once(vm).chain(gm));
            r
        }
    }

    /// The pixel stage's library (none: a draw without one), made at its first use.
    pub fn pixel(&self, f: &super::PipeFactory, po: Option<&rdna::translate::Output>) -> Result<vk::Pipeline, String> {
        self.pixel_stage(f, po).map(|(p, _)| p)
    }

    fn pixel_stage(&self, f: &super::PipeFactory, po: Option<&rdna::translate::Output>) -> Result<(vk::Pipeline, bool), String> {
        let key = Self::pixel_key(po);
        self.stage(b'f', key, || self.make_pixel(f, po, key, true))
    }

    /// The preparation's (`libprep`): the pixel stage's library made into the store, not kept.
    pub fn prepare_pixel(&self, f: &super::PipeFactory, po: &rdna::translate::Output) -> Result<(), String> {
        let key = Self::pixel_key(Some(po));
        let (p, _) = self.make_pixel(f, Some(po), key, false)?;
        unsafe { f.device.destroy_pipeline(p, None) };
        Ok(())
    }

    fn pixel_key(po: Option<&rdna::translate::Output>) -> u64 {
        let mut k = crate::store::Key::new(b"f1");
        match po {
            Some(p) => k.words(&p.spirv),
            None => k.u64(0),
        }
        k.get()
    }

    fn make_pixel(&self, f: &super::PipeFactory, po: Option<&rdna::translate::Output>, key: u64, linked: bool) -> Result<(vk::Pipeline, bool), String> {
        let dev = &f.device;
        {
            let pm = po.map(|p| stage_module(dev, &p.spirv)).transpose()?;
            let stages: Vec<vk::PipelineShaderStageCreateInfo> = pm.map(|m| crate::gpu::stage_info(vk::ShaderStageFlags::FRAGMENT, m)).into_iter().collect();
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let dss = vk::PipelineDepthStencilStateCreateInfo::default();
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&GFX_DYNS);
            let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
            let info = vk::GraphicsPipelineCreateInfo::default().flags(vk::PipelineCreateFlags::LIBRARY_KHR).stages(&stages).multisample_state(&ms).depth_stencil_state(&dss).dynamic_state(&dy).layout(self.layout).push_next(&mut lib);
            let r = Self::through(f, b'f', key, info);
            self.modules_done(dev, linked && r.is_ok(), pm.into_iter());
            r
        }
    }

    /// A draw's pipeline linked from its stages' libraries and its interfaces' (each made at its
    /// first use).
    fn link(&self, f: &super::PipeFactory, vo: &rdna::translate::Output, po: Option<&rdna::translate::Output>, d: &GfxDesc) -> Result<(vk::Pipeline, std::time::Duration, bool), String> {
        use std::sync::atomic::Ordering::Relaxed;
        let dev = &f.device;
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&GFX_DYNS);
        // (The vertex input: none, the stages fetch their own; the topology's class.)
        let vi = self.lib(b'i', d.topology_class as u64, &|| {
            let vis = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology_of(d.topology_class));
            let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let info = vk::GraphicsPipelineCreateInfo::default().flags(vk::PipelineCreateFlags::LIBRARY_KHR).vertex_input_state(&vis).input_assembly_state(&ia).dynamic_state(&dy).push_next(&mut lib);
            create_one(dev, vk::PipelineCache::null(), info).map_err(|e| format!("vertex input library: {e:?}"))
        })?;
        let (pr, vs_warm) = self.vertex_stage(f, vo, d.rect, d.depth_clamp, po.map_or(0, |p| p.in_mask))?;
        let (fs, ps_warm) = self.pixel_stage(f, po)?;
        // (The fragment output: the targets' formats, blending and write masks.)
        let okey = {
            use std::hash::Hash;
            let mut k = crate::store::Key::new(b"o1");
            d.colors.hash(&mut k);
            d.depth.hash(&mut k);
            d.blend.hash(&mut k);
            d.masks.hash(&mut k);
            k.get()
        };
        let fo = self.lib(b'o', okey, &|| {
            let atts = blend_states(d);
            let formats: Vec<vk::Format> = d.colors[..atts.len()].to_vec();
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let has_stencil = matches!(d.depth, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT);
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(d.depth).stencil_attachment_format(if has_stencil { d.depth } else { vk::Format::UNDEFINED });
            let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
            let info = vk::GraphicsPipelineCreateInfo::default().flags(vk::PipelineCreateFlags::LIBRARY_KHR).color_blend_state(&cb).multisample_state(&ms).dynamic_state(&dy).push_next(&mut rendering).push_next(&mut lib);
            create_one(dev, vk::PipelineCache::null(), info).map_err(|e| format!("fragment output library: {e:?}"))
        })?;
        let libs = [vi, pr, fs, fo];
        let mut li = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
        let info = vk::GraphicsPipelineCreateInfo::default().layout(self.layout).push_next(&mut li);
        let t = std::time::Instant::now();
        let r = create_one(dev, vk::PipelineCache::null(), info).map_err(|e| format!("link: {e:?}"));
        let ns = t.elapsed().as_nanos() as u64;
        self.links.fetch_add(1, Relaxed);
        self.link_ns.fetch_add(ns, Relaxed);
        self.link_max_ns.fetch_max(ns, Relaxed);
        r.map(|p| (p, std::time::Duration::from_nanos(ns), vs_warm && ps_warm))
    }

    /// Diagnosis: the libraries made so far by kind (vertex inputs, vertex stages, pixel stages,
    /// fragment outputs), their pipelines' handles (`gpu::pipeline_mem`).
    pub fn handles(&self) -> [Vec<u64>; 4] {
        use ash::vk::Handle;
        let mut v: [Vec<u64>; 4] = Default::default();
        let m = self.libs.lock().unwrap_or_else(|e| e.into_inner());
        for ((k, _), c) in m.iter() {
            if let Some(Ok(p)) = c.get() {
                v[lib_index(*k)].push(p.as_raw());
            }
        }
        v
    }

    /// Every library destroyed, and the layouts (the device's end).
    pub fn destroy(&self, d: &ash::Device) {
        let m = std::mem::take(&mut *self.libs.lock().unwrap_or_else(|e| e.into_inner()));
        for (_, c) in m {
            if let Some(Ok(p)) = c.get() {
                unsafe { d.destroy_pipeline(*p, None) };
            }
        }
        if let Some(k) = &self.modules {
            for m in std::mem::take(&mut *k.lock().unwrap_or_else(|e| e.into_inner())) {
                unsafe { d.destroy_shader_module(m, None) };
            }
        }
        unsafe {
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }

    pub fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut *self.notes.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn status(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let m = |i: usize| self.made[i].load(Relaxed);
        let ms = |i: usize| self.made_ns[i].load(Relaxed) as f64 / 1e6;
        let links = self.links.load(Relaxed);
        format!(
            "graphics by stage: libraries made: {} vertex stages ({:.0} ms), {} pixel stages ({:.0} ms), {} vertex inputs, {} fragment outputs ({:.0} ms); {links} pipelines linked ({:.3} ms each, {:.2} ms at most); {} pairs made whole instead",
            m(1),
            ms(1),
            m(2),
            ms(2),
            m(0),
            m(3),
            ms(0) + ms(3),
            if links > 0 { self.link_ns.load(Relaxed) as f64 / 1e6 / links as f64 } else { 0.0 },
            self.link_max_ns.load(Relaxed) as f64 / 1e6,
            self.refused.load(Relaxed)
        )
    }
}

/// A graphics pipeline made off the executor's thread, its descriptor set not yet made
/// (`Exec::gfx_from`, on the executor's thread: the set binds the executor's buffers).
pub struct BuiltGfx {
    link: Option<(std::time::Duration, bool)>,
    pub pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    /// Its layouts are the libraries' shared ones (`GfxLibs`), not its own.
    shared: bool,
    bindings: Vec<rdna::translate::Binding>,
    pub made_in: std::time::Duration,
    pub translated_in: std::time::Duration,
    /// The worker thread's CPU time for it (`super::Built::cpu_in`).
    pub cpu_in: std::time::Duration,
    marked: bool,
    heavy: usize,
}

impl BuiltGfx {
    /// Its pipeline (and layouts of its own) destroyed (the preparation's: made for the store, not
    /// kept), as `Exec::free_built_gfx`.
    pub fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            if !self.shared {
                d.destroy_pipeline_layout(self.layout, None);
                d.destroy_descriptor_set_layout(self.set_layout, None);
            }
        }
    }
}

/// The graphics pipeline of a vertex and pixel stage with `d` baked, on any thread
/// (`super::PipeFactory`; the runtime builds a draw's ahead of it on worker threads as it builds
/// the dispatches', NATIVE-DESIGN.md 8.1): its modules translated (`super::trcache`), its layouts
/// and the pipeline made through the driver's cache. Its descriptor set is the executor's
/// (`Exec::gfx_from`). (`vh`, `ph`: the vertex and pixel programs' hashes, for `super::trcache`.)
pub fn build_gfx(f: &super::PipeFactory, vh: u64, ph: u64, vs: (&[rdna::Inst], &rdna::analysis::Plan, &rdna::translate::Spec), ps: Option<(&[rdna::Inst], &rdna::analysis::Plan, &rdna::translate::Spec)>, d: &GfxDesc) -> Result<BuiltGfx, String> {
    use rdna::translate::BindingKind as K;
    let t = std::time::Instant::now();
    let mut vo = super::trcache::translate(vh, vs.0, vs.1, vs.2)?;
    let mut po = match ps {
        Some(p) => Some(super::trcache::translate(ph, p.0, p.1, p.2)?),
        None => None,
    };
    // (Exact write-backs: marked modules past the limit made unmarked, `super::MARKED_BLOCKS_MAX`.)
    let is_marked = |o: &rdna::translate::Output| o.bindings.iter().any(|b| matches!(b.kind, K::Marks));
    let mut marked = is_marked(&vo) || po.as_ref().is_some_and(is_marked);
    let blocks = super::spv_blocks(&vo.spirv) + po.as_ref().map_or(0, |p| super::spv_blocks(&p.spirv));
    let mut heavy = 0;
    // (By stage, each stage's own size decides, as the preparation makes its library (`libprep`):
    // the pair's sum would ask for libraries the preparation never made. A pair left with one
    // stage marked and the other made unmarked is made unmarked whole: its stores all by range.)
    let by_stage = f.gfx_libs.is_some() && gpl_in_play();
    if by_stage && marked {
        let over = |o: &rdna::translate::Output| is_marked(o) && super::spv_blocks(&o.spirv) > super::MARKED_BLOCKS_MAX;
        let (v_over, p_over) = (over(&vo), po.as_ref().is_some_and(over));
        if v_over || p_over {
            heavy = blocks;
            if is_marked(&vo) {
                vo = super::trcache::translate(vh, vs.0, vs.1, &super::unmarked(vs.2))?;
            }
            if let (true, Some(p)) = (po.as_ref().is_some_and(is_marked), ps) {
                po = Some(super::trcache::translate(ph, p.0, p.1, &super::unmarked(p.2))?);
            }
            marked = false;
        }
    } else if marked && blocks > super::MARKED_BLOCKS_MAX {
        heavy = blocks;
        vo = super::trcache::translate(vh, vs.0, vs.1, &super::unmarked(vs.2))?;
        po = match ps {
            Some(p) => Some(super::trcache::translate(ph, p.0, p.1, &super::unmarked(p.2))?),
            None => None,
        };
        marked = false;
    }
    if let Ok(mut m) = super::PIPE_MODULES.lock() {
        *m = std::iter::once(vo.spirv.clone()).chain(po.as_ref().map(|p| p.spirv.clone())).collect();
    }
    let translated_in = t.elapsed();
    let mut bindings = vo.bindings.clone();
    if let Some(p) = &po {
        bindings.extend(p.bindings.iter().cloned());
    }
    // (By stage where the device has pipeline libraries: linked from the stages' libraries,
    // NATIVE-DESIGN.md 9 step 4; else, or for a pair whose bindings do not fit their layout, made
    // whole.)
    if let Some(l) = f.gfx_libs.as_ref().filter(|_| gpl_in_play()) {
        if GfxLibs::stage_fits(&vo.bindings, 0) && po.as_ref().is_none_or(|p| GfxLibs::stage_fits(&p.bindings, GFX_PS_BASE)) {
            match l.link(f, &vo, po.as_ref(), d) {
                Ok((p, elapsed, warm)) => return Ok(BuiltGfx { pipeline: p, link: Some((elapsed, warm)), layout: l.layout, set_layout: l.set_layout, shared: true, bindings, made_in: t.elapsed(), translated_in, cpu_in: std::time::Duration::ZERO, marked, heavy }),
                Err(e) => l.refuse(format!("vs {vh:016x} ps {ph:016x}: {e}")),
            }
        } else {
            l.refuse(format!("vs {vh:016x} ps {ph:016x}: its bindings outside the shared layout"));
        }
    }
    let dev = &f.device;
    let (set_layout, layout) = crate::gpu::module_layout_on(dev, f.heap_layout, &bindings)?;
    let destroy = || unsafe {
        dev.destroy_pipeline_layout(layout, None);
        dev.destroy_descriptor_set_layout(set_layout, None);
    };
    // (`DS_NATIVE_COLD=1`: each module unique to the boot, `gpu::cold`.)
    let module = |code: &[u32]| {
        let code = crate::gpu::cold_code(code);
        vkr(unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }, "shader module")
    };
    let vm = match module(&vo.spirv) {
        Ok(m) => m,
        Err(e) => {
            destroy();
            return Err(e);
        }
    };
    let pm = match po.as_ref().map(|p| module(&p.spirv)).transpose() {
        Ok(m) => m,
        Err(e) => {
            unsafe { dev.destroy_shader_module(vm, None) };
            destroy();
            return Err(e);
        }
    };
    let mut stages = vec![crate::gpu::stage_info(vk::ShaderStageFlags::VERTEX, vm)];
    let gm = if d.rect {
        let mask = vo.param_mask | po.as_ref().map_or(0, |p| p.in_mask);
        match module(&rdna::translate::gs::rect_list_gs(vo.param_mask, mask)) {
            Ok(m) => Some(m),
            Err(e) => {
                unsafe {
                    dev.destroy_shader_module(vm, None);
                    if let Some(m) = pm {
                        dev.destroy_shader_module(m, None);
                    }
                }
                destroy();
                return Err(e);
            }
        }
    } else {
        None
    };
    if let Some(m) = gm {
        stages.push(crate::gpu::stage_info(vk::ShaderStageFlags::GEOMETRY, m));
    }
    if let Some(m) = pm {
        stages.push(crate::gpu::stage_info(vk::ShaderStageFlags::FRAGMENT, m));
    }
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology_of(d.topology_class));
    let vps = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default().depth_clamp_enable(d.depth_clamp).polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let dss = vk::PipelineDepthStencilStateCreateInfo::default();
    let atts = blend_states(d);
    let formats: Vec<vk::Format> = d.colors[..atts.len()].to_vec();
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&GFX_DYNS);
    let has_stencil = matches!(d.depth, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT);
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(d.depth).stencil_attachment_format(if has_stencil { d.depth } else { vk::Format::UNDEFINED });
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vps)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&dss)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(layout)
        .push_next(&mut rendering)];
    let r = match &f.store {
        Some(s) => {
            // (Keyed by what the driver is given: the stages' code, the bindings, the fixed
            // state; NATIVE-DESIGN.md 9 step 3.)
            use std::hash::Hash;
            let mut k = crate::store::Key::new(b"g1");
            k.words(&vo.spirv);
            match &po {
                Some(p) => k.words(&p.spirv),
                None => k.u64(0),
            }
            if d.rect {
                k.u64(vo.param_mask as u64);
                k.u64(po.as_ref().map_or(0, |p| p.in_mask) as u64);
            }
            for b in &bindings {
                k.u64(b.binding as u64);
                k.bytes(format!("{:?}", b.kind).as_bytes());
            }
            d.hash(&mut k);
            s.make(dev, 'g', k.get(), &|cache, flags| {
                let mut i = info[0];
                i.flags = flags;
                crate::gpu::driver_call(3, || unsafe { dev.create_graphics_pipelines(cache, &[i], None) }).map(|v| v[0]).map_err(|(_, e)| e)
            })
            .map(|(p, _)| p)
        }
        None => crate::gpu::driver_call(3, || unsafe { dev.create_graphics_pipelines(f.pcache, &info, None) }).map(|v| v[0]).map_err(|(_, e)| e),
    };
    unsafe {
        dev.destroy_shader_module(vm, None);
        if let Some(m) = pm {
            dev.destroy_shader_module(m, None);
        }
        if let Some(m) = gm {
            dev.destroy_shader_module(m, None);
        }
    }
    match r {
        Ok(p) => Ok(BuiltGfx { pipeline: p, link: None, layout, set_layout, shared: false, bindings, made_in: t.elapsed(), translated_in, cpu_in: std::time::Duration::ZERO, marked, heavy }),
        Err(e) => {
            destroy();
            Err(format!("graphics pipeline: {e:?}"))
        }
    }
}

impl Exec {
    /// The graphics pipeline of a vertex and pixel stage with `d` baked, made on the executor's
    /// thread (`build_gfx`, then `gfx_from`).
    pub fn gfx_pipe(&self, vh: u64, ph: u64, vs: (&[rdna::Inst], &rdna::analysis::Plan, &rdna::translate::Spec), ps: Option<(&[rdna::Inst], &rdna::analysis::Plan, &rdna::translate::Spec)>, d: &GfxDesc) -> Result<GfxPipe, String> {
        super::PIPE_PHASE.store(1, std::sync::atomic::Ordering::Relaxed);
        let r = build_gfx(&self.pipe_factory(), vh, ph, vs, ps, d).and_then(|b| {
            super::PIPE_PHASE.store(2, std::sync::atomic::Ordering::Relaxed);
            self.gfx_from(b)
        });
        super::PIPE_PHASE.store(0, std::sync::atomic::Ordering::Relaxed);
        r
    }

    /// A graphics pipeline built by `build_gfx` made usable: its set 0 bound to the executor's
    /// record ring and helper buffers (lane 0's written-bit map: the draws are lane 0's).
    pub fn gfx_from(&self, b: BuiltGfx) -> Result<GfxPipe, String> {
        use rdna::translate::BindingKind as K;
        self.gpu.pcache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        let BuiltGfx { pipeline, link, layout, set_layout, shared, bindings, made_in, translated_in, marked, heavy, .. } = b;
        let destroy = |g: &crate::gpu::Gpu| unsafe {
            g.device.destroy_pipeline(pipeline, None);
            if !shared {
                g.device.destroy_pipeline_layout(layout, None);
                g.device.destroy_descriptor_set_layout(set_layout, None);
            }
        };
        let mut binds = Vec::new();
        for b in &bindings {
            match b.kind {
                K::SgprData => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.ring_gpu(), super::ring_bytes())),
                K::Gds => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.gds.buffer, self.gds.size)),
                K::Watchdog => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.watch.buffer, self.watch.size)),
                K::Debug => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.debug.buffer, self.debug.size)),
                K::Marks if self.lane_marks(0).is_some() => {
                    let m = self.lane_marks(0).unwrap();
                    binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, m.buffer, m.size));
                }
                K::Address(_) => {}
                ref k => {
                    destroy(&self.gpu);
                    return Err(format!("binding {k:?}"));
                }
            }
        }
        // (A linked pipeline's set shared with every other of the same bindings: all of them take
        // the libraries' one layout and bind the executor's few buffers, `shared_set`.)
        let made = if shared && shared_sets_on() { self.shared_set(set_layout, &binds).map(|s| (vk::DescriptorPool::null(), s)) } else { self.gpu.buffer_set(set_layout, &binds) };
        let (pool, set) = match made {
            Ok(x) => x,
            Err(e) => {
                destroy(&self.gpu);
                return Err(e);
            }
        };
        Ok(GfxPipe { pipeline, link, layout, set_layout, shared, pool, set, made_in, translated_in, marked, heavy })
    }

    /// Set 0 of a linked graphics pipeline: one for each distinct set of bindings, made at its
    /// first use and kept as long as the executor (its pool destroyed with it). Each pipeline had
    /// a pool and set of its own, ~5,000 a walk.
    fn shared_set(&self, layout: vk::DescriptorSetLayout, binds: &[(u32, vk::DescriptorType, vk::Buffer, u64)]) -> Result<vk::DescriptorSet, String> {
        use ash::vk::Handle;
        let mut key: Vec<(u32, i32, u64, u64)> = binds.iter().map(|&(b, t, buf, n)| (b, t.as_raw(), buf.as_raw(), n)).collect();
        key.sort_unstable();
        let key = (layout.as_raw(), key);
        let mut m = self.shared_sets.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, set)) = m.get(&key) {
            return Ok(set);
        }
        let made = self.gpu.buffer_set(layout, binds)?;
        m.insert(key, made);
        Ok(made.1)
    }

    /// The linked graphics pipelines' distinct sets so far (`shared_set`).
    pub fn shared_sets(&self) -> usize {
        self.shared_sets.lock().map_or(0, |m| m.len())
    }

    /// A pipeline built by `build_gfx` and never used, destroyed.
    pub fn free_built_gfx(&self, b: BuiltGfx) {
        unsafe {
            self.gpu.device.destroy_pipeline(b.pipeline, None);
            if !b.shared {
                self.gpu.device.destroy_pipeline_layout(b.layout, None);
                self.gpu.device.destroy_descriptor_set_layout(b.set_layout, None);
            }
        }
    }

    pub fn free_gfx_pipe(&self, p: GfxPipe) {
        unsafe {
            self.gpu.device.destroy_pipeline(p.pipeline, None);
            self.gpu.device.destroy_descriptor_pool(p.pool, None);
            if !p.shared {
                self.gpu.device.destroy_pipeline_layout(p.layout, None);
                self.gpu.device.destroy_descriptor_set_layout(p.set_layout, None);
            }
        }
    }

    /// An attachment view of one level and layer of `img`.
    pub fn attachment_view(&self, img: &super::NImage, format: vk::Format, level: u32, layer: u32) -> Result<vk::ImageView, String> {
        // (A level past the image's chain: its last, `images::chain_levels`.)
        let level = level.min(img.desc.levels.max(1) - 1);
        let depth = img.aspect.contains(vk::ImageAspectFlags::DEPTH);
        let aspect = if depth && matches!(img.desc.format, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT) { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { img.aspect };
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: level, level_count: 1, base_array_layer: layer, layer_count: 1 };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT });
        let vt = if img.desc.ty3d { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let ci = vk::ImageViewCreateInfo::default().image(img.image).view_type(vt).format(format).subresource_range(range).push_next(&mut usage);
        vkr(unsafe { self.gpu.device.create_image_view(&ci, None) }, "attachment view")
    }

    /// Records a draw: both stages' records into the ring (placed), the
    /// attachments' rendering around it, its dynamic state. Draws with the same targets join one
    /// batch (`Batch`), recorded when anything else is (`Exec::end_pass`); a conditional draw (the
    /// CP's COND_EXEC) and the stencil probe's are recorded at once in a rendering instance of their
    /// own, as before 2026-11-30 (`DS_NATIVE_EXEC_BATCH=0`: every draw so).
    pub fn draw(&mut self, p: &GfxPipe, vs_rec: &[u32], ps_rec: Option<&[u32]>, t: &Targets, s: &DynState, args: DrawArgs) -> Result<(), String> {
        let at_v = self.ring_alloc(4 * vs_rec.len() as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(vs_rec.as_ptr() as *const u8, self.rec_ptr().add(at_v as usize), 4 * vs_rec.len()) };
        let at_p = match ps_rec {
            Some(r) => {
                let a = self.ring_alloc(4 * r.len() as u64)?;
                unsafe { std::ptr::copy_nonoverlapping(r.as_ptr() as *const u8, self.rec_ptr().add(a as usize), 4 * r.len()) };
                a
            }
            None => 0,
        };
        // (Its records' loads copied from the mirror before it.)
        let mut copies = std::mem::take(&mut self.draw_copies);
        copies.clear();
        self.rec_load_copies(0, at_v, &mut copies);
        if ps_rec.is_some() {
            self.rec_load_copies(1, at_p, &mut copies);
        }
        self.rec_loads = [Vec::new(), Vec::new()];
        let mut push = [0u8; 8];
        push[..4].copy_from_slice(&((at_v / 4) as u32).to_le_bytes());
        push[4..].copy_from_slice(&((at_p / 4) as u32).to_le_bytes());
        self.draw_placed(p, push, copies, t, s, args, &[])
    }

    /// `rec_loads[k]` as copies from the mirror into the record at ring offset `at` (bytes).
    fn rec_load_copies(&self, k: usize, at: u64, copies: &mut Vec<vk::BufferCopy>) {
        for &(d, a, n) in &self.rec_loads[k] {
            if n > 0 && a & 3 == 0 && self.mirror.contains(a, 4 * n as u64) {
                copies.push(vk::BufferCopy { src_offset: a - self.mirror.base, dst_offset: at + 4 * d as u64, size: 4 * n as u64 });
            }
        }
    }

    /// Draws joined with user words of their own (the runtime's `Front::join_items`: records alike
    /// but for their user words, NATIVE-DESIGN.md 10 step 3) as one multi-draw of the batched
    /// pipeline (`Spec::batched`): the vertex stage's record (placed) written to the ring once for
    /// each of `users` with those user words in it, its loads (`rec_loads`, as `draw`'s) copied
    /// into each, the pixel stage's once; then a table of `BATCH_DRAW_ENTRY_DWORDS` a draw, draw
    /// `k`'s entry its record `of[k]`'s SGPR data offset and the pixel stage's; push byte 0 the
    /// table's offset. The rest as `draw`. `gather` (empty: the indirect records `args` names):
    /// each draw's indirect record's guest address and the rebase added to its first index (its
    /// index buffer's distance from the one `args` binds, in indices), the records gathered by
    /// the guard pass (`guard_gather`).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_items(&mut self, p: &GfxPipe, vs_rec: &[u32], users: &[&[u32]], of: &[u32], ps_rec: Option<&[u32]>, t: &Targets, s: &DynState, args: DrawArgs, gather: &[(u64, u32)]) -> Result<(), String> {
        if of.iter().any(|&r| r as usize >= users.len()) {
            return Err(format!("a joined draw's table names a record past its {}", users.len()));
        }
        let at_p = match ps_rec {
            Some(r) => {
                let a = self.ring_alloc(4 * r.len() as u64)?;
                unsafe { std::ptr::copy_nonoverlapping(r.as_ptr() as *const u8, self.rec_ptr().add(a as usize), 4 * r.len()) };
                a
            }
            None => 0,
        };
        let mut copies = std::mem::take(&mut self.draw_copies);
        copies.clear();
        if ps_rec.is_some() {
            self.rec_load_copies(1, at_p, &mut copies);
        }
        let k = (rdna::translate::SGPR_DATA_USER as usize).min(vs_rec.len());
        let mut at: Vec<u32> = Vec::with_capacity(users.len());
        for u in users {
            let a = self.ring_alloc(4 * vs_rec.len() as u64)?;
            let n = u.len().min(k);
            // SAFETY: the ring's `4 * vs_rec.len()` bytes at `a`, ours until the work reading them
            // has run.
            unsafe {
                // (The user data first, then the record's rest: each byte written once, front to
                // back, as the ring in video memory is written across the bus. `n <= vs_rec.len()`.)
                let dst = self.rec_ptr().add(a as usize);
                std::ptr::copy_nonoverlapping(u.as_ptr() as *const u8, dst, 4 * n);
                std::ptr::copy_nonoverlapping(vs_rec.as_ptr().add(n) as *const u8, dst.add(4 * n), 4 * (vs_rec.len() - n));
            }
            self.rec_load_copies(0, a, &mut copies);
            at.push((a / 4) as u32);
        }
        self.rec_loads = [Vec::new(), Vec::new()];
        let entry = rdna::translate::BATCH_DRAW_ENTRY_DWORDS as usize;
        let tab = self.ring_alloc(4 * (entry * of.len()) as u64)?;
        // SAFETY: as above, the table's bytes.
        unsafe {
            let w = self.rec_ptr().add(tab as usize) as *mut u32;
            for (j, &r) in of.iter().enumerate() {
                std::ptr::write_unaligned(w.add(entry * j), at[r as usize]);
                std::ptr::write_unaligned(w.add(entry * j + 1), (at_p / 4) as u32);
            }
        }
        let mut push = [0u8; 8];
        push[..4].copy_from_slice(&((tab / 4) as u32).to_le_bytes());
        self.stats.item_draws += of.len() as u64;
        self.stats.item_records += users.len() as u64;
        self.draw_placed(p, push, copies, t, s, args, gather)
    }

    /// A draw whose records are in the ring (`draw`, `draw_items`): `push` its SGPR data offsets
    /// (or its table's), `copies` its records' loads from the mirror, `gather` its indirect
    /// records gathered from anywhere (`draw_items`).
    #[allow(clippy::too_many_arguments)]
    fn draw_placed(&mut self, p: &GfxPipe, push: [u8; 8], mut copies: Vec<vk::BufferCopy>, t: &Targets, s: &DynState, args: DrawArgs, gather: &[(u64, u32)]) -> Result<(), String> {
        if let DrawArgs::Indexed { index, .. } = args {
            if !self.mirror.contains(index, 4) {
                return Err(format!("indices at {index:#x} outside the mirror"));
            }
        }
        if let DrawArgs::Indirect { args: a, max, stride, count, index } = args {
            if index.is_some_and(|(i, _, _)| !self.mirror.contains(i, 4)) {
                return Err(format!("indices at {:#x} outside the mirror", index.map_or(0, |x| x.0)));
            }
            if gather.is_empty() {
                if !self.mirror.contains(a, max as u64 * stride as u64) || count.is_some_and(|c| !self.mirror.contains(c, 4)) {
                    return Err(format!("indirect arguments at {a:#x} outside the mirror"));
                }
                self.mirror.claim(&self.gpu, a, max as u64 * stride as u64)?;
            } else {
                if gather.len() != max as usize || count.is_some() {
                    return Err(format!("a gathered draw's {} records for {max}", gather.len()));
                }
                for &(g, _) in gather {
                    if !self.mirror.contains(g, stride as u64) {
                        return Err(format!("indirect arguments at {g:#x} outside the mirror"));
                    }
                    self.mirror.claim(&self.gpu, g, stride as u64)?;
                }
            }
        }
        if let Some(a) = self.when {
            if self.mirror.contains(a & !3, 4) {
                self.mirror.claim(&self.gpu, a & !3, 4)?;
            }
        }
        let ncol = t.colors.iter().rposition(|c| c.is_some()).map(|i| i + 1).unwrap_or(0);
        let has_stencil = t.depth.is_some_and(|(_, st)| st);
        let mut key = super::PassKey { colors: [vk::ImageView::null(); 8], n: ncol, depth: t.depth.map_or(vk::ImageView::null(), |(v, _)| v), stencil: has_stencil, extent: t.extent };
        for (k, c) in t.colors.iter().enumerate().take(8) {
            key.colors[k] = c.unwrap_or(vk::ImageView::null());
        }
        let clear_only = t.ds_clear.is_some() && t.colors.iter().all(|c| c.is_none());
        if self.when.is_some() || self.stencil_probe || !batch_on() {
            return self.draw_alone(p, copies, key, push, clear_only, t, s, args, gather);
        }
        // (An indirect draw's records through the guard pass, recorded before the batch's rendering
        // instance: a record past 2^28 vertices (count times instances) is not the console's draw,
        // and such a shadow draw lost 4-2's device. Allocated first: a wrap of its ring records the
        // open batch and waits for all the work.)
        let (call, guard) = match args {
            DrawArgs::Direct { count, instances, first_vertex, first_instance } => (Call::Direct { count, instances, first_vertex, first_instance }, None),
            DrawArgs::Indexed { count, instances, index, ty, base_vertex, first_instance, index_bytes } => (Call::Indexed { count, instances, index: index - self.mirror.base, index_bytes: index_bytes.min(self.mirror.size.saturating_sub(index - self.mirror.base)), ty, base_vertex, first_instance }, None),
            DrawArgs::Indirect { max, count: None, index, .. } if !gather.is_empty() => {
                // (Gathered: the copies end to end, a record's dwords apart.)
                let m = self.mirror.base;
                let words = if index.is_some() { 5 } else { 4 };
                let (b, o, j) = self.guard_gather(gather, words, 1 << 28, super::GUARD_DRAW)?;
                (Call::Indirect { buf: b, off: o, max, stride: 4 * words, count: None, index: index.map(|(i, ty, n)| (i - m, ty, n.min(self.mirror.size.saturating_sub(i - m)))) }, Some(j))
            }
            DrawArgs::Indirect { args: a, max, stride, count, index } => {
                let m = self.mirror.base;
                // (After the open batch's last draw of the same pipeline and shape: its records end
                // to end with that one's, `guard_alloc`'s `follow`.)
                let follow = super::guard_follow_on() && count.is_none() && self.batch.as_ref().and_then(|b| b.draws.last()).is_some_and(|q| q.pipeline == p.pipeline && q.set == p.set && matches!(q.call, Call::Indirect { stride: qs, count: None, index: qi, .. } if qs == stride && qi.map(|x| x.1) == index.map(|x| x.1)));
                let (rb, ro, job) = if max > 0 {
                    let (b, o, j) = self.guard_alloc(a, max, stride, if index.is_some() { 5 } else { 4 }, 1 << 28, super::GUARD_DRAW, follow)?;
                    (b, o, Some(j))
                } else {
                    (self.mirror.buffer, a - m, None)
                };
                (Call::Indirect { buf: rb, off: ro, max, stride, count: count.map(|c| c - m), index: index.map(|(i, ty, n)| (i - m, ty, n.min(self.mirror.size.saturating_sub(i - m)))) }, job)
            }
        };
        // (Its records' loads copied from the mirror before the batch's rendering instance, `copies`.)
        // (Other targets, a barrier due, no command buffer, or a batch a draw that writes memory
        // ended: the batch so far recorded, the barrier after it, and a new batch.)
        let (jok, rs, ws) = self.draw_join;
        let joins = |b: &Batch| b.key == key && (!b.writes || (join_writes() && b.jok && jok && !spans_meet(rs, b.wspan) && !spans_meet(ws, b.rspan)));
        if self.cb.is_none() || self.dirty || self.batch.as_ref().is_none_or(|b| !joins(b)) {
            let why = if self.cb.is_none() {
                1
            } else if self.dirty {
                2
            } else {
                match self.batch.as_ref() {
                    None => 0,
                    Some(b) if b.key != key => 3,
                    Some(_) => 4,
                }
            };
            self.stats.batch_why[why] += 1;
            // (Why a batch whose draws write memory was not joined: counted, and logged with an
            // example every 200,000.)
            if why == 4 {
                use std::sync::atomic::Ordering;
                let b = self.batch.as_ref().unwrap();
                let k = if !join_writes() { 0 } else if !b.jok { 1 } else if !jok { 2 } else if spans_meet(rs, b.wspan) { 3 } else { 4 };
                let n = JOIN_WHY[k].fetch_add(1, Ordering::Relaxed);
                if n % 50_000 == 0 {
                    if let Ok(mut g) = JOIN_EXAMPLE.lock() {
                        g[k] = format!("reads {rs:x?}, writes {ws:x?}; the batch's reads {:x?}, writes {:x?}", b.rspan, b.wspan);
                    }
                }
            }
            self.cb_in(false)?;
            let mut colors = [None; 8];
            colors[..ncol].copy_from_slice(&t.colors[..ncol]);
            // (The worker's given back first, `give_back`; none waits for its lock.)
            if self.batch_spare.is_empty() {
                if let Ok(mut g) = BATCH_BACK.try_lock() {
                    self.batch_spare.append(&mut g);
                }
            }
            let (copies0, guards0, draws0) = self.batch_spare.pop().unwrap_or_default();
            self.batch = Some(Batch { key, colors, depth: t.depth, extent: t.extent, copies: copies0, guards: guards0, draws: draws0, writes: false, jok: true, rspan: None, wspan: None });
        }
        self.stats.ring_loads += copies.iter().map(|r| r.size / 4).sum::<u64>();
        let b = self.batch.as_mut().unwrap();
        b.copies.extend(copies.drain(..));
        self.draw_copies = copies;
        b.guards.extend(guard);
        // (`DS_NATIVE_MDI_CENSUS=1`: could it join the draw before it in one multi-draw?)
        if super::mdi_census() {
            let sig = super::state_sig(s);
            let same = b.draws.last().is_some_and(|q| q.pipeline == p.pipeline && q.set == p.set) && sig == self.mdi_last_sig;
            self.stats.mdi_draws += 1;
            if same {
                self.stats.mdi_joins += 1;
            }
            if let Call::Indirect { buf, off, stride, count, index, .. } = call {
                self.stats.mdi_indirect += 1;
                if let (true, Some(Call::Indirect { buf: pb, off: po, max: pm, stride: ps, count: pc, index: pi })) = (same, b.draws.last().map(|q| q.call)) {
                    if pb == buf && ps == stride && pc.is_none() && count.is_none() && pi.map(|x| x.1) == index.map(|x| x.1) {
                        self.stats.mdi_ind_joins += 1;
                        if off == po + pm as u64 * ps as u64 {
                            self.stats.mdi_contig += 1;
                        }
                    }
                }
            }
            self.mdi_last_sig = sig;
        }
        b.draws.push(BatchDraw { pipeline: p.pipeline, layout: p.layout, set: p.set, push, state: *s, ds_clear: t.ds_clear, clear_only, call, marker: None, hash: 0 });
        b.writes |= self.draw_writes;
        if self.draw_writes {
            b.jok &= jok;
        }
        b.rspan = span_union(b.rspan, rs);
        b.wspan = span_union(b.wspan, ws);
        if matches!(args, DrawArgs::Indirect { .. }) {
            self.stats.indirect += 1;
        }
        if self.serial {
            self.need_full();
        }
        self.stats.draws += 1;
        Ok(())
    }

    /// A draw recorded at once in a rendering instance of its own (`draw`): conditional ones, the
    /// stencil probe's, and every draw with `DS_NATIVE_EXEC_BATCH=0`.
    #[allow(clippy::too_many_arguments)]
    fn draw_alone(&mut self, p: &GfxPipe, mut copies: Vec<vk::BufferCopy>, key: super::PassKey, push: [u8; 8], clear_only: bool, t: &Targets, s: &DynState, args: DrawArgs, gather: &[(u64, u32)]) -> Result<(), String> {
        // (Its records through the guard pass outside the rendering instance, as `draw`'s.)
        let guarded = match args {
            DrawArgs::Indirect { index, .. } if !gather.is_empty() => Some(self.guard_args_gather(gather, if index.is_some() { 5 } else { 4 }, 1 << 28, super::GUARD_DRAW)?),
            DrawArgs::Indirect { args: a, max, stride, index, .. } if max > 0 => Some(self.guard_args(a, max, stride, if index.is_some() { 5 } else { 4 }, 1 << 28, super::GUARD_DRAW)?),
            _ => None,
        };
        let cb = self.cb_in(false)?;
        if !copies.is_empty() {
            unsafe { self.rc.cmd_copy_buffer(cb, self.mirror.buffer, self.ring_gpu(), &copies) };
            self.stats.ring_loads += copies.iter().map(|r| r.size / 4).sum::<u64>();
            self.full_barrier(cb);
        }
        copies.clear();
        self.draw_copies = copies;
        // (Begun outside the rendering instance, ended after it.)
        let begun = self.begin_when(cb)?;
        let att = |v: vk::ImageView| vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
        let colors: Vec<vk::RenderingAttachmentInfo> = t.colors.iter().take(key.n).map(|c| c.map_or(vk::RenderingAttachmentInfo::default(), att)).collect();
        let depth = t.depth.map(|(v, _)| att(v));
        let stencil = t.depth.filter(|(_, st)| *st).map(|(v, _)| att(v));
        let mut ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: t.extent.0, height: t.extent.1 } }).layer_count(1).color_attachments(&colors);
        if let Some(dd) = depth.as_ref() {
            ri = ri.depth_attachment(dd);
        }
        if let Some(ss) = stencil.as_ref() {
            ri = ri.stencil_attachment(ss);
        }
        let call = match args {
            DrawArgs::Direct { count, instances, first_vertex, first_instance } => Call::Direct { count, instances, first_vertex, first_instance },
            DrawArgs::Indexed { count, instances, index, ty, base_vertex, first_instance, index_bytes } => Call::Indexed { count, instances, index: index - self.mirror.base, index_bytes: index_bytes.min(self.mirror.size.saturating_sub(index - self.mirror.base)), ty, base_vertex, first_instance },
            DrawArgs::Indirect { args: a, max, stride, count, index } => {
                let m = self.mirror.base;
                let (rb, ro) = guarded.unwrap_or((self.mirror.buffer, a - m));
                // (Gathered: the copies end to end, a record's dwords apart.)
                let stride = if gather.is_empty() { stride } else if index.is_some() { 20 } else { 16 };
                Call::Indirect { buf: rb, off: ro, max, stride, count: count.map(|c| c - m), index: index.map(|(i, ty, n)| (i - m, ty, n.min(self.mirror.size.saturating_sub(i - m)))) }
            }
        };
        let probe = self.stencil_probe && stencil.is_some();
        self.stats.passes += 1;
        let dr = BatchDraw { pipeline: p.pipeline, layout: p.layout, set: p.set, push, state: *s, ds_clear: t.ds_clear, clear_only, call, marker: None, hash: 0 };
        if super::defer::is_deferred(cb) {
            // (Deferred: the draw as a batch of its own on the worker, between its condition's
            // begin and end in the executor's list; no stencil probe there.)
            let mut colors = [None; 8];
            colors[..key.n].copy_from_slice(&t.colors[..key.n]);
            let b = Batch { key, colors, depth: t.depth, extent: t.extent, copies: Vec::new(), guards: Vec::new(), draws: vec![dr], writes: false, jok: true, rspan: None, wspan: None };
            self.defer_batch(b);
        } else {
            unsafe { self.gpu.device.cmd_begin_rendering(cb, &ri) };
            self.record_draw(cb, &dr, probe);
            unsafe { self.gpu.device.cmd_end_rendering(cb) };
        }
        self.end_when(cb, begun);
        if matches!(args, DrawArgs::Indirect { .. }) {
            self.stats.indirect += 1;
        }
        if self.serial {
            self.need_full();
        }
        self.stats.draws += 1;
        Ok(())
    }

    /// Records a batch (`Exec::end_pass`): its records' copies and guard passes, one barrier, its
    /// rendering instance and draws (`record_batch_with`).
    pub(super) fn record_batch(&mut self, cb: vk::CommandBuffer, b: Batch) {
        let ctx = self.rec_ctx();
        let guard = self.guard_pipe();
        let mut cache = std::mem::take(&mut self.gfx_state);
        let serial = self.cb_serial;
        if !b.copies.is_empty() || !b.guards.is_empty() {
            self.stats.full_barriers += 1;
        }
        self.stats.passes += 1;
        record_batch_with(&ctx, guard, cb, &b, &mut cache, serial, &mut |cb, k, h| self.gmark(cb, k, h));
        self.gfx_state = cache;
        // (Its guard passes bound the guard's pipeline: the compute binding this command buffer
        // held is gone. Kept, the next dispatch of the program bound before ran the guard kernel
        // with its record's offset for addresses, reading at wild ones until the device was lost,
        // runs -230131, -230601, -231020.)
        if !b.guards.is_empty() {
            self.cbind = None;
        }
        // (Its vectors kept for the next batches, emptied.)
        if self.batch_spare.len() < 4 {
            let Batch { mut copies, mut guards, mut draws, .. } = b;
            copies.clear();
            guards.clear();
            draws.clear();
            self.batch_spare.push((copies, guards, draws));
        }
    }

    /// One draw's commands inside its rendering instance (`record_draw_with`).
    fn record_draw(&mut self, cb: vk::CommandBuffer, dr: &BatchDraw, probe: bool) {
        let ctx = self.rec_ctx();
        let mut cache = std::mem::take(&mut self.gfx_state);
        let serial = self.cb_serial;
        record_draw_with(&ctx, cb, dr, probe, &mut cache, serial, &mut |cb, k, h| self.gmark(cb, k, h));
        self.gfx_state = cache;
    }
}

impl Batch {
    /// Whether it has records' copies or guard passes (a barrier before its rendering instance).
    pub(crate) fn copies_or_guards(&self) -> bool {
        !self.copies.is_empty() || !self.guards.is_empty()
    }
}

/// What recording a batch needs of the executor besides the batch (`record_batch_with`): the
/// device, the buffers its copies and calls read, the descriptor heap, the checkpoints. Made once
/// (`Exec::rec_ctx`); the recording worker holds one too (`RecWorker`).
/// Binds the title's index buffer at mirror offset `at`, `bytes` long where the device reads 0
/// past a sized bind (maintenance5 with robustness2, `RecCtx::m5`), as the title's GPU does past
/// INDEX_BUFFER_SIZE; else to the mirror's end.
unsafe fn bind_index(ctx: &RecCtx, cb: vk::CommandBuffer, m: vk::Buffer, at: u64, ty: vk::IndexType, bytes: u64) {
    match &ctx.m5 {
        // (0: no size known, to the mirror's end.)
        Some(m5) if bytes > 0 => unsafe { m5.cmd_bind_index_buffer2(cb, m, at, bytes, ty) },
        _ => unsafe { ctx.device.cmd_bind_index_buffer(cb, m, at, ty) },
    }
}

pub(crate) struct RecCtx {
    pub(crate) m5: Option<ash::khr::maintenance5::Device>,
    pub(crate) device: ash::Device,
    pub(crate) mirror: vk::Buffer,
    pub(crate) ring: vk::Buffer,
    pub(crate) heap_set: vk::DescriptorSet,
    pub(crate) ckpt: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    pub(crate) cond: Option<ash::ext::conditional_rendering::Device>,
    pub(crate) marker: Option<ash::amd::buffer_marker::Device>,
}

/// Records batch `b` into `cb`: its records' copies, its guard passes (`guard`, the guard pass's
/// pipeline and layout) and a barrier after them, then its rendering instance with its draws.
/// `cache` the command buffer's graphics state (`serial` its number), `mark` the GPU profile's
/// marks (none on the recording worker).
pub(crate) fn record_batch_with(ctx: &RecCtx, guard: Option<(vk::Pipeline, vk::PipelineLayout)>, cb: vk::CommandBuffer, b: &Batch, cache: &mut super::GfxCache, serial: u64, mark: &mut dyn FnMut(vk::CommandBuffer, u8, u64)) {
    let d = &ctx.device;
    if !b.copies.is_empty() {
        unsafe { d.cmd_copy_buffer(cb, ctx.mirror, ctx.ring, &b.copies) };
        mark(cb, super::GK_COPY, 0);
    }
    if !b.guards.is_empty() {
        if let Some(g) = guard {
            // Keep mixed writer batches on their original guard launches.
            super::guard::record_guards_with(d, cb, g, &b.guards, !b.writes);
        }
        mark(cb, super::GK_GUARD, 0);
    }
    if !b.copies.is_empty() || !b.guards.is_empty() {
        super::full_barrier_on(d, cb);
        mark(cb, super::GK_BARRIER, 0);
    }
    let att = |v: vk::ImageView| vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
    let colors: Vec<vk::RenderingAttachmentInfo> = b.colors[..b.key.n].iter().map(|c| c.map_or(vk::RenderingAttachmentInfo::default(), att)).collect();
    let depth = b.depth.map(|(v, _)| att(v));
    let stencil = b.depth.filter(|(_, st)| *st).map(|(v, _)| att(v));
    let mut ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: b.extent.0, height: b.extent.1 } }).layer_count(1).color_attachments(&colors);
    if let Some(dd) = depth.as_ref() {
        ri = ri.depth_attachment(dd);
    }
    if let Some(ss) = stencil.as_ref() {
        ri = ri.stencil_attachment(ss);
    }
    unsafe { d.cmd_begin_rendering(cb, &ri) };
    for dr in &b.draws {
        record_draw_with(ctx, cb, dr, false, cache, serial, mark);
    }
    unsafe { d.cmd_end_rendering(cb) };
}

/// One draw's commands inside its rendering instance: what changed of its state since the command
/// buffer's last draw (`GfxCache`), its records' offsets, its clear, the draw.
pub(crate) fn record_draw_with(ctx: &RecCtx, cb: vk::CommandBuffer, dr: &BatchDraw, probe: bool, cache: &mut super::GfxCache, serial: u64, mark: &mut dyn FnMut(vk::CommandBuffer, u8, u64)) {
    let d = &ctx.device;
    let s = &dr.state;
    unsafe {
        // (Only what changed since this command buffer's last draw, `GfxCache`.)
        let c = &mut *cache;
        if c.serial != serial {
            *c = super::GfxCache { serial, ..Default::default() };
        }
        if c.pipeline != dr.pipeline {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, dr.pipeline);
            c.pipeline = dr.pipeline;
        }
        let sets = (dr.layout, dr.set, ctx.heap_set);
        if c.sets != Some(sets) {
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, dr.layout, 0, &[dr.set, ctx.heap_set], &[]);
            c.sets = Some(sets);
        }
        d.cmd_push_constants(cb, dr.layout, vk::ShaderStageFlags::ALL, 0, &dr.push);
        let vp = s.viewport;
        let vpk = [vp.x.to_bits(), vp.y.to_bits(), vp.width.to_bits(), vp.height.to_bits(), vp.min_depth.to_bits(), vp.max_depth.to_bits()];
        if c.viewport != Some(vpk) {
            d.cmd_set_viewport(cb, 0, &[s.viewport]);
            c.viewport = Some(vpk);
        }
        let sc = (s.scissor.offset.x, s.scissor.offset.y, s.scissor.extent.width, s.scissor.extent.height);
        if c.scissor != Some(sc) {
            d.cmd_set_scissor(cb, 0, &[s.scissor]);
            c.scissor = Some(sc);
        }
        // (As main does it: the attachment cleared over the scissor.)
        if let Some((aspect, depth, stencil)) = dr.ds_clear {
            let ca = vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil } } };
            d.cmd_clear_attachments(cb, &[ca], &[vk::ClearRect { rect: s.scissor, base_array_layer: 0, layer_count: 1 }]);
        }
        if probe {
            let ca = vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::STENCIL, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0x5A } } };
            d.cmd_clear_attachments(cb, &[ca], &[vk::ClearRect { rect: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 64, height: 64 } }, base_array_layer: 0, layer_count: 1 }]);
        }
        let c = &mut *cache;
        if !c.fixed {
            d.cmd_set_line_width(cb, 1.0);
            d.cmd_set_rasterizer_discard_enable(cb, false);
            d.cmd_set_depth_bounds_test_enable(cb, false);
            c.fixed = true;
        }
        let raster = (s.cull, s.front, s.topology, s.restart);
        if c.raster != Some(raster) {
            d.cmd_set_cull_mode(cb, s.cull);
            d.cmd_set_front_face(cb, s.front);
            d.cmd_set_primitive_topology(cb, s.topology);
            d.cmd_set_primitive_restart_enable(cb, s.restart);
            c.raster = Some(raster);
        }
        let depth = (s.z_test, s.z_write, s.z_op);
        if c.depth != Some(depth) {
            d.cmd_set_depth_test_enable(cb, s.z_test);
            d.cmd_set_depth_write_enable(cb, s.z_write);
            d.cmd_set_depth_compare_op(cb, s.z_op);
            c.depth = Some(depth);
        }
        let st = (s.s_test, s.stencil);
        if c.stencil != Some(st) {
            d.cmd_set_stencil_test_enable(cb, s.s_test);
            for (k, face) in [(0usize, vk::StencilFaceFlags::FRONT), (1, vk::StencilFaceFlags::BACK)] {
                let o = s.stencil[k];
                d.cmd_set_stencil_op(cb, face, o.0, o.1, o.2, o.3);
                d.cmd_set_stencil_reference(cb, face, o.4);
                d.cmd_set_stencil_compare_mask(cb, face, o.5);
                d.cmd_set_stencil_write_mask(cb, face, o.6);
            }
            c.stencil = Some(st);
        }
        let bias = s.bias.map(|(k, cl, sl)| [k.to_bits(), cl.to_bits(), sl.to_bits()]);
        if c.bias != Some(bias) {
            d.cmd_set_depth_bias_enable(cb, s.bias.is_some());
            if let Some((k, cl, sl)) = s.bias {
                d.cmd_set_depth_bias(cb, k, cl, sl);
            } else {
                d.cmd_set_depth_bias(cb, 0.0, 0.0, 0.0);
            }
            c.bias = Some(bias);
        }
        let blend = s.blend_constants.map(f32::to_bits);
        if c.blend != Some(blend) {
            d.cmd_set_blend_constants(cb, &s.blend_constants);
            c.blend = Some(blend);
        }
        let m = ctx.mirror;
        match dr.call {
            _ if dr.clear_only => {}
            Call::Direct { count, instances, first_vertex, first_instance } => d.cmd_draw(cb, count, instances.max(1), first_vertex, first_instance),
            Call::Indexed { count, instances, index, ty, base_vertex, first_instance, index_bytes } => {
                bind_index(ctx, cb, m, index, ty, index_bytes);
                d.cmd_draw_indexed(cb, count, instances.max(1), 0, base_vertex, first_instance);
            }
            Call::Indirect { buf, off, max, stride, count, index } => {
                if let Some((i, ty, n)) = index {
                    bind_index(ctx, cb, m, i, ty, n);
                    match count {
                        Some(c) => d.cmd_draw_indexed_indirect_count(cb, buf, off, m, c, max, stride),
                        None => d.cmd_draw_indexed_indirect(cb, buf, off, max, stride),
                    }
                } else {
                    match count {
                        Some(c) => d.cmd_draw_indirect_count(cb, buf, off, m, c, max, stride),
                        None => d.cmd_draw_indirect(cb, buf, off, max, stride),
                    }
                }
            }
        }
        if let (Some(mk), Some(ck)) = (dr.marker, ctx.ckpt.as_ref()) {
            ck.cmd_set_checkpoint(cb, mk as usize as *const std::ffi::c_void);
        }
    }
    if dr.hash != 0 {
        mark(cb, super::GK_DRAW, dr.hash);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rect_out_pads_to_one_form() {
        // Inside the pad: the same locations whatever the pixel stage reads.
        assert_eq!(super::rect_out(0b1010, 0b1011), 0b1010 | super::RECT_PAD);
        assert_eq!(super::rect_out(0b1010, 0), 0b1010 | super::RECT_PAD);
        assert_eq!(super::rect_out(1 << 20, 0b1), (1 << 20) | super::RECT_PAD);
        // Past it: the pixel stage's own.
        assert_eq!(super::rect_out(0, 1 << 20), 1 << 20);
        let w = rdna::translate::gs::rect_list_gs(0b1010, super::rect_out(0b1010, 0));
        assert_eq!(w[0], 0x0723_0203);
    }
}
