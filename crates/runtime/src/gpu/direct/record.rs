//! Values frozen by the readers, before C2 owns any part of a walk.

use ash::vk;

use super::super::{game::TraceId, setters};
use super::super::readers::{A10_COPY_CAPACITY, FrozenMember, IndirectPublication, ProgramOrigin, WalkTitle};

pub const SHADOW_WALK: u32 = 0xad8bc0;
pub const RECORD_BYTES: usize = 20;
pub const MAX_MEMBERS: usize = A10_COPY_CAPACITY / RECORD_BYTES;
pub const COLOR_SLOTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Title,
    CardData,
    HeaderPair,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    /// Reader receipt, scoped to this record's mapping and walk.
    Receipt(u64),
    /// Reader-proved reaching generation of the card-consumed bytes.
    Reaching { mapping: u64, generation: u64 },
    HeaderPair(ProgramOrigin),
    /// A10's original proof token. This is copied, never re-opened.
    A10(IndirectPublication),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field<T> {
    Read { value: T, class: Class, version: Version },
    Unreadable { field: &'static str, trace: TraceId },
}

impl<T> Field<T> {
    pub const fn unreadable(field: &'static str, reason: &'static str, next_rva: u32) -> Self {
        Self::Unreadable { field, trace: TraceId { reason, next_rva } }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NotOwned {
    pub field: &'static str,
    pub trace: &'static str,
    pub next_rva: u32,
}

impl NotOwned {
    pub const fn at(field: &'static str, trace: &'static str, next_rva: u32) -> Self {
        Self { field, trace, next_rva }
    }

    pub const fn reason(field: &'static str) -> Self {
        Self::at(field, field, 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    pub rva: u32,
    pub kind: i32,
    /// The mask argument of the single-mask entry point.
    pub mask: u64,
    pub single_mask: bool,
    pub draw_index: i32,
}

impl Family {
    pub fn fits(self) -> bool {
        self.rva == SHADOW_WALK && self.kind == 0 && self.single_mask
    }
}

pub struct NativeWalk<'a> {
    pub family: Family,
    pub identity: Field<WalkTitle>,
    pub technique: Field<u32>,
    pub state: WalkState,
    pub defaults: &'a [DefaultWord],
    pub setter_census: setters::Summary,
    pub materials: &'a [MaterialRun],
    pub runs: &'a [StateRun<'a>],
    /// In issue order. The reader supplies this slice from its per-thread storage.
    pub members: &'a [NativeMember],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfiguredPass {
    pub depth_view: Option<u64>,
    pub depth_format: Option<vk::Format>,
    pub samples: vk::SampleCountFlags,
    pub extent: vk::Extent2D,
    pub color_count: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub view: u64,
    pub backing: u64,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attachments {
    pub depth_stencil: Option<View>,
    pub colors: [Option<View>; COLOR_SLOTS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadStore {
    pub load: vk::AttachmentLoadOp,
    pub store: vk::AttachmentStoreOp,
}

#[derive(Clone, Copy)]
pub struct WalkState {
    pub configured: Field<ConfiguredPass>,
    pub attachments: Field<Attachments>,
    pub area: Field<vk::Rect2D>,
    pub samples: Field<vk::SampleCountFlags>,
    pub load_store: Field<LoadStore>,
    pub layers: Field<u32>,
    pub resolve: Field<bool>,
    pub color_count: Field<u8>,
    pub viewport: Field<[u32; 6]>,
    pub scissor: Field<vk::Rect2D>,
    pub topology: Field<u32>,
    pub depth_test: Field<bool>,
    pub depth_write: Field<bool>,
    pub depth_compare: Field<u32>,
    pub stencil_test: Field<bool>,
    pub stencil: [Field<Stencil>; 2],
    pub depth_bias_enable: Field<bool>,
    /// Constant, clamp and slope, already scaled by the reaching game path.
    pub depth_bias: Field<[u32; 3]>,
    pub line_width: Field<u32>,
    pub depth_bounds: Field<[u32; 2]>,
    pub colors: [Field<Color>; COLOR_SLOTS],
    pub blend_constants: Field<[u32; 4]>,
    pub logic_op: Field<vk::LogicOp>,
}

#[derive(Clone, Copy)]
pub struct Stencil {
    pub ops: [u32; 3],
    pub compare: u32,
    pub compare_mask: u8,
    pub write_mask: u8,
    pub test_ref: u8,
    pub op_ref: u8,
}

#[derive(Clone, Copy)]
pub struct Color {
    pub enable: bool,
    pub control: u32,
    pub write_mask: u8,
}

#[derive(Clone, Copy, Debug)]
pub enum DefaultSource {
    GameWord { field: &'static str, source: &'static str },
    ConsoleReset { value: u64, source: &'static str },
    HostConstant { value: u64, why: &'static str },
    Unreadable(&'static str),
}

#[derive(Clone, Copy)]
pub struct DefaultRow {
    pub field: &'static str,
    pub source: DefaultSource,
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum DefaultState {
    PrimitiveRestart,
    RasterizerDiscard,
    DepthBoundsTest,
    DepthClamp,
    DepthClip,
    SampleMask,
    AlphaToCoverage,
    AlphaToOne,
    LogicOpEnable,
    PolygonMode,
}

const fn console_reset(field: &'static str, register: setters::Field) -> DefaultRow {
    let (value, source) = register.reset();
    DefaultRow { field, source: DefaultSource::ConsoleReset { value, source } }
}

pub(super) const LINE_WIDTH_DEFAULT: DefaultRow =
    console_reset("dynamic.state.raster.line_width", setters::Field::LineWidth);

pub const DEFAULTS: [DefaultRow; 10] = [
    console_reset("pipeline.primitive_restart", setters::Field::Restart),
    console_reset("pipeline.rasterizer_discard", setters::Field::Discard),
    DefaultRow {
        field: "raster.depth_bounds_test",
        source: DefaultSource::GameWord {
            field: "raster.depth_bounds_test",
            source: "DB_DEPTH_CONTROL constructor +0x902450, bit 3 of the title word (clear on this family)",
        },
    },
    console_reset("raster.depth_clamp", setters::Field::DepthClamp),
    DefaultRow {
        field: "raster.depth_clip",
        source: DefaultSource::GameWord {
            field: "raster.depth_clip",
            source: "game_immediate_closed_window: OR 0x04000000 at +0x903857/+0x994f22, AND 0xf3ffffff at +0x903845/+0x994afe/+0x994f0c",
        },
    },
    console_reset("raster.sample_mask", setters::Field::SampleMask),
    console_reset("raster.alpha_to_coverage", setters::Field::AlphaToCoverage),
    DefaultRow {
        field: "raster.alpha_to_one",
        source: DefaultSource::HostConstant { value: 0, why: "no console register; the pixel shader's alpha is exported as written" },
    },
    console_reset("blend.logic_op_enable", setters::Field::LogicOp),
    DefaultRow {
        field: "raster.polygon_mode",
        source: DefaultSource::GameWord {
            field: "raster.polygon_mode",
            source: "PA_SU_SC_MODE_CNTL constructor +0x902350 (fill 0x40, line 0x20); LINE when u8[u64[C+0x68]+0xd86] != 0, read per walk",
        },
    },
];

const _: () = {
    let mut i = 0;
    while i < DEFAULTS.len() {
        let source = match DEFAULTS[i].source {
            DefaultSource::GameWord { source, .. } | DefaultSource::ConsoleReset { source, .. } => source,
            DefaultSource::HostConstant { why, .. } | DefaultSource::Unreadable(why) => why,
        };
        assert!(!source.is_empty(), "name the evidence for each C2 default row");
        i += 1;
    }
};

pub struct DefaultWord {
    pub field: &'static str,
    pub value: Field<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    pub wrapper: u64,
    pub header: u64,
    pub entry: u64,
    /// Stamped once per header generation by the shader reader.
    pub content_hash: Field<u64>,
}

pub struct MaterialRun {
    pub material: Field<u64>,
    pub vertex: Field<Stage>,
    pub pixel: Field<Option<Stage>>,
    pub vs_wave_size: Field<u8>,
    pub ps_wave_size: Field<u8>,
    pub ps_input_address: Field<u32>,
    pub ps_color_exports: Field<[u8; COLOR_SLOTS]>,
    pub ps_early_tests: Field<EarlyTests>,
    pub mrt_class: Field<[u8; COLOR_SLOTS]>,
    pub early_ok: Field<bool>,
    pub cull: Field<vk::CullModeFlags>,
    pub front: Field<vk::FrontFace>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EarlyTests {
    pub enabled: bool,
    pub depth: bool,
    pub stencil_test: bool,
    pub stencil_op: bool,
    pub coverage_to_mask: bool,
    pub sample_mask: bool,
    pub z_format: u8,
}

pub const ROOT_SLOTS: [u8; 5] = [1, 4, 6, 8, 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexStream {
    pub vsharp: [[u32; 4]; 11],
    pub pointer: u64,
}

pub struct StateRun<'a> {
    pub material: u16,
    pub state_address: Field<u64>,
    pub root: Field<u64>,
    pub stream: Field<VertexStream>,
    /// The reaching inline V# at S+8. Compared with P[0] on ordinary runs.
    pub index_descriptor: Field<[u32; 4]>,
    pub ordinary: Field<bool>,
    /// Native staging snapshots, in ROOT_SLOTS order, with their seal proofs.
    pub slots: [Field<RootSlot<'a>>; ROOT_SLOTS.len()],
}

#[derive(Clone, Copy)]
pub struct RootSlot<'a> {
    pub address: u64,
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawWords(pub [u32; 5]);

impl DrawWords {
    pub fn expanded(self) -> (u32, u32, u32, i32, u32) {
        let [indices, instances, first, vertex, instance] = self.0;
        (indices, instances, first, vertex as i32, instance)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberDraw {
    pub base: u64,
    pub words: DrawWords,
}

#[derive(Clone, Copy)]
pub struct NativeMember {
    pub walk: WalkTitle,
    pub bit: u16,
    pub run: u16,
    pub offset: Field<u32>,
    pub draw: Field<MemberDraw>,
    pub modifier: Field<u64>,
    pub instance_location: Field<u32>,
}

impl NativeMember {
    /// Takes the already-frozen A10 payload and its proof. No reader is called.
    pub fn from_frozen(frozen: &FrozenMember<'_>, run: u16, offset: Field<u32>,
                       modifier: Field<u64>, instance_location: Field<u32>) -> Self {
        let draw = match frozen.indirect {
            Ok(copy) => Field::Read {
                value: MemberDraw { base: copy.base, words: DrawWords(copy.words) },
                class: Class::CardData,
                version: Version::A10(copy.reaching()),
            },
            Err(reason) => Field::unreadable("argument.words", reason.name(), 0xad8f00),
        };
        Self { walk: frozen.walk, bit: frozen.bit, run, offset, draw, modifier, instance_location }
    }
}
