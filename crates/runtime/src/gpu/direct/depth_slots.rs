//! Native lowering of the Spot pass's family-2 slot draws (DrawIndexOffset form only).
//!
//! The game issues slots 1 and 3 of a Spot pass through its model-list renderer (consumer 0 at `0xab57d0`): technique 0
//! for slot 1 (`0xa1303c`) and `0xc` for slot 3 (`0xa1307f`), one `DrawIndexOffset` per row (`0x91440c`). This module
//! turns the checked words of one such row into a typed `SlotDraw`, looks its shader pair up in the native store,
//! values its bindings and appends the Vulkan commands to the held list. Native means the game's data, values, order
//! and results are the PS5 game's own; the engine's side (Vulkan, the translator and its store, buffers, bindings) is
//! ours. Every value a draw uses is a `Field` the readers proved. The old core may only compare (`Witness`) or veto.
//!
//! The call order the integration wires, once per Spot pass and then once per draw:
//!
//! 1. `SlotPass::check` (pass inventory forms, inherited state) gives a `CheckedPass`.
//! 2. `SlotDraw::from_words(&checked, &words)` gives the draw, or a `Refused`.
//! 3. `SlotDraw::lookup(&store)` gives the `Stored` pair, or `slot_pair_unstored`.
//! 4. `SlotEpoch::open(source)` (once per pass, before the first draw's bind and so before the pass's first source read)
//!    takes the settle source's epoch. `SlotDraw::bind_ordered(..)` (at the bind) evaluates the guest words, keeps them
//!    and what it read (`PartWords`) and checks the shape: no resolver, no handle. It gives a `SlotBound` stamped with
//!    that epoch. (`SlotDraw::bind` is the unstamped form: its draws are refused by `close_draws_ordered`.)
//! 5. `close_draws_ordered(..)` (at the close, after the dp record and the backing recheck, before the SGPR upload) checks
//!    every draw was bound under the epoch, refuses a kept read inside the pass's write set, asks the source once for
//!    every draw's kept reads against the epoch (`slot_words_unsettled`, the source's cause in the field), rereads them,
//!    then resolves each draw's index and resources through a `SlotResolver` into a `SlotRun`, patching the info words
//!    into the part's block. The store handle is looked up again there. Nothing waits: a pending writer, the reader's
//!    own queue's included, is a refusal. `close_draws` is the older form, whose epoch comes after the reads (a lost
//!    epoch: events between the bind and the close are not seen); it is kept for fixtures.
//! 6. `SlotRun::push` adds the run to the part's `PartRecorder` after its `start`; `append` records one draw.
//!
//! Nothing here runs unless `native_pass::boot_request().prepare` is set (`armed`): `from_words`, `check` and the
//! recorder entry points return `slot_off` first, before reading a field, a guest word or the store.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use rdna::translate::ResSpec;

use super::bindings::{Cx, Descriptor, Descriptors, GuestWords, INFO_DWORDS, PartWords, ReadLog, StageEval, Tally, UserWords, evaluate_stage};
use super::counts::C2Price;
use super::derive::Index;
use super::device::{Capabilities, Device};
use super::draw::Draw;
use super::part::{self, DsRegs, EmitState, GS_USER_DATA, GameFixed, RasterEmission, RasterRegs, Refusal};
use super::plan::{Kind, Lowered, LoweredResource, LoweredStage, SgprIface, Src, WRITE_STAGES};
use super::record::{Class, Field, VertexStream, Version};
use super::ring::{self, RING_BYTES};
use super::store::{Binding, PreparedObjects};
use super::store_client::{self, SealedPair, SettleEpoch, SettleSource, Settled, SpanKind};
use super::walk::{IndexBinding, PartRecorder, PreparedRun};
use crate::gpu::desc::Tsharp;
use crate::gpu::forward::PacketWord;
use crate::mem::GuestCopyError;
use crate::gpu::native_pass::rres_slot::IndexArgs;
use super::super::{readers::PacketHeader, tables};

pub(in crate::gpu::native_pass) const SLOT_0: u8 = 0;
pub(in crate::gpu::native_pass) const SLOT_1: u8 = 1;
pub(in crate::gpu::native_pass) const SLOT_3: u8 = 3;
/// `u32[C+0x138]` at each slot's consumer call: `0xa13008` for slots 0 and 1, `0xa13063` for slot 3.
const TECHNIQUE_SLOT_1: u32 = 0;
const TECHNIQUE_SLOT_3: u32 = 0xc;
/// `u32[row+0x18]` bit 3: the row takes the DrawIndexIndirectMulti path (`0xaba900`).
const ROW_MULTI: u32 = 8;
/// `u32[E+8]` bit 2: the encoder binds no index buffer, and the multi path is not taken.
const ENCODER_NO_INDEX: u32 = 4;
/// The only primitive the slot draws carry: the literal 4 `0xac3580` passes to `0x914360`.
const TRIANGLE_LIST: u32 = 4;
/// The word of a root table's slot table that names the root semantic (`store_client::ROOT_SEMANTIC`).
const UD_DIRECT: u64 = 0;
const ROOT_SEMANTIC: u64 = 1;
const VTE_DIRECT: u32 = 0x43f;

/// Whether the native pass is armed for this boot. Off means no work: no read, no store access, no storage.
pub(in crate::gpu::native_pass) fn armed() -> bool {
    super::super::boot_request().prepare
}

// ---------------------------------------------------------------------------------------------
// Refusals

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum SlotRefusal {
    /// The native pass is not armed.
    Off,
    /// The pass record shows slot 0 draws.
    Slot0,
    /// The pass record shows a kind-6 fade-out walk.
    FadeWalk,
    /// The pass record shows the optional drawer (`0xa1305e`, draws at `0xa9ccd1`).
    OptionalDrawer,
    /// The row takes the DrawIndexIndirectMulti path (`0xa2a20a`), or the pass record shows such draws.
    IndirectMulti,
    /// A slot the Spot pass does not have.
    UnknownSlot,
    /// The technique at the call is not the slot's (slot 1: 0, slot 3: 0xc).
    Technique,
    /// A word is unread, or its source is not one the lowering accepts for it.
    StateUnread,
    /// A binding source (root, stream, index choice, instance word) is unproven or inconsistent.
    BindingUnproven,
    /// Colour writes or blending are not proven off for the depth-only pass.
    ColourWrite,
    /// The stencil words or references that the draw consumes are not proven.
    StencilUnproven,
    /// The pair has no store entry.
    PairUnstored,
    /// The close's resolution of the stage headers gives another store entry than the bind's lookup did.
    PairDiffers,
    /// Not a triangle list.
    Topology,
    /// The index range is empty, unaligned or outside the geometry's index buffer.
    IndexBounds,
    /// The index V#'s stride is neither 2 nor 4 bytes: no index width is proven, and none is defaulted.
    IndexWidth,
    /// A draw's kept bind reads are not settled at the close (a GPU-ordered write may be pending, a byte changed since
    /// the bind, or the mapping moved).
    WordsUnsettled,
    /// A draw's kept bind reads overlap a range the pass itself writes (its depth, stencil or HTILE planes): the bind
    /// kept the bytes from before the pass's writes, which the hardware's draw would see after them. A local C2-W
    /// name; the dp record has no variant for it.
    WordsPassWritten,
    /// The pass's write set is not proven, so no kept read can be shown disjoint from it.
    WriteSetUnproven,
    /// The SH user-data words at the root slot of a stage are not proven (unseeded, or not a proven record word).
    RootShUnread,
    /// The SH user-data words at the root slot of a stage are not the root table address the draw was lowered with.
    RootShDiffers,
    /// A refusal the resolver gave, under the name it gave (`ResolveRefusal`).
    Resolver(&'static str),
    /// A refusal the shared lowering names.
    State(Refusal),
}

impl SlotRefusal {
    pub(in crate::gpu::native_pass) const OWN: &[Self] = &[
        Self::Off, Self::Slot0, Self::FadeWalk, Self::OptionalDrawer, Self::IndirectMulti, Self::UnknownSlot,
        Self::Technique, Self::StateUnread, Self::BindingUnproven, Self::ColourWrite, Self::StencilUnproven,
        Self::PairUnstored, Self::PairDiffers, Self::Topology, Self::IndexBounds, Self::IndexWidth, Self::WordsUnsettled,
        Self::WordsPassWritten, Self::WriteSetUnproven, Self::RootShUnread, Self::RootShDiffers,
    ];

    pub(in crate::gpu::native_pass) const fn name(self) -> &'static str {
        match self {
            Self::Off => "slot_off",
            Self::Slot0 => "slot0_unsupported",
            Self::FadeWalk => "fade_walk_unsupported",
            Self::OptionalDrawer => "optional_drawer_unsupported",
            Self::IndirectMulti => "indirect_multi_unsupported",
            Self::UnknownSlot => "slot_unknown",
            Self::Technique => "slot_technique_differs",
            Self::StateUnread => "slot_state_unread",
            Self::BindingUnproven => "slot_binding_unproven",
            Self::ColourWrite => "slot_colour_write",
            Self::StencilUnproven => "slot_stencil_unproven",
            Self::PairUnstored => "slot_pair_unstored",
            Self::PairDiffers => "slot_pair_differs",
            Self::Topology => "slot_topology_unsupported",
            Self::IndexBounds => "slot_index_bounds",
            Self::IndexWidth => "slot_index_width_unproven",
            Self::WordsUnsettled => "slot_words_unsettled",
            Self::WordsPassWritten => "slot_words_pass_written",
            Self::WriteSetUnproven => "slot_write_set_unproven",
            Self::RootShUnread => "root_sh_unread",
            Self::RootShDiffers => "root_sh_differs",
            Self::Resolver(name) => name,
            Self::State(refusal) => refusal.name(),
        }
    }
}

/// A named refusal and the field that caused it (empty when no single field did).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Refused {
    pub reason: SlotRefusal,
    pub field: &'static str,
}

impl Refused {
    const fn new(reason: SlotRefusal, field: &'static str) -> Self { Self { reason, field } }

    const fn state(refusal: Refusal, field: &'static str) -> Self { Self::new(SlotRefusal::State(refusal), field) }

    pub(in crate::gpu::native_pass) const fn name(self) -> &'static str { self.reason.name() }
}

type Check<T> = Result<T, Refused>;

/// A word the readers proved, from either source class the family-2 words come from: a reader receipt (CPU title and
/// row words) or a reaching generation (words the card or a later consumer reads).
fn take<T: Copy>(field: Field<T>, name: &'static str) -> Check<T> {
    match field {
        Field::Read { value, class, version } if matches!((class, version),
            (Class::Title, Version::Receipt(_)) | (Class::CardData, Version::Reaching { .. })) => Ok(value),
        Field::Read { .. } | Field::Unreadable { .. } => Err(Refused::new(SlotRefusal::StateUnread, name)),
    }
}

// ---------------------------------------------------------------------------------------------
// The pass

/// What the pass record shows the game issued in this Spot pass: the number of draws of each form this lowering does
/// not own. Any nonzero count keeps the whole pass old; an unread count does too.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct PassForms {
    pub slot0: Field<u32>,
    pub fade_walks: Field<u32>,
    pub optional_drawers: Field<u32>,
    pub indirect_multi: Field<u32>,
}

impl PassForms {
    pub(in crate::gpu::native_pass) fn check(&self) -> Check<()> {
        let rows = [
            (self.slot0, "forms.slot0", SlotRefusal::Slot0),
            (self.fade_walks, "forms.fade_walks", SlotRefusal::FadeWalk),
            (self.optional_drawers, "forms.optional_drawers", SlotRefusal::OptionalDrawer),
            (self.indirect_multi, "forms.indirect_multi", SlotRefusal::IndirectMulti),
        ];
        for (count, name, reason) in rows {
            if take(count, name)? != 0 { return Err(Refused::new(reason, name)); }
        }
        Ok(())
    }
}

/// The state every slot draw of the pass inherits: the words the pass's own calls set (`0xa12ed1` attachments,
/// `0xa12ffc` depth/stencil preset, the viewport and scissor, the clip word), each as the readers proved it.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct SlotPass {
    pub forms: PassForms,
    /// The render area (width, height).
    pub extent: Field<[u32; 2]>,
    /// All eight colour slots of the pass bind are null.
    pub colours_null: Field<bool>,
    /// PA_CL_CLIP_CNTL (context 0x204).
    pub clip: Field<u32>,
    /// PA_CL_VTE_CNTL (0x206).
    pub vte: Field<u32>,
    /// PA_CL_VPORT scale/offset words, 0x10f to 0x114.
    pub viewport: Field<[u32; 6]>,
    /// The four (top-left, bottom-right) scissor word pairs: 0x00c, 0x081, 0x090 and 0x094.
    pub scissors: Field<[(u32, u32); 4]>,
    /// DB_Z_INFO and DB_STENCIL_INFO (0x010, 0x011).
    pub depth_words: Field<[u32; 2]>,
    /// DB_DEPTH_CONTROL (0x200) and DB_STENCIL_CONTROL (0x10b): the preset the pass set.
    pub controls: Field<[u32; 2]>,
    /// The stencil reference and mask words (0x10c, 0x10d). Read only when the controls make them matter.
    pub stencil: Field<[u32; 2]>,
    /// DB_RENDER_CONTROL (0x000).
    pub db_render: Field<u32>,
    /// The four sample registers 0x201, 0x292, 0x293 and 0x2f8.
    pub samples: Field<[u32; 4]>,
    /// The console reset of the sample mask is proven to stand (no game write in the closed window).
    pub sample_mask_reset: Field<bool>,
    /// The console reset of alpha to coverage is proven to stand.
    pub alpha_to_coverage_reset: Field<bool>,
}

const SAMPLE_REGISTERS: [u16; 4] = [0x201, 0x292, 0x293, 0x2f8];

/// The context registers and words a draw's lowering took, for the integration to compare with the old core's live
/// registers. A mismatch vetoes the draw; the old core never supplies a value.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct Witness {
    words: [(u16, u32); 40],
    len: u8,
}

impl Witness {
    const fn new() -> Self { Self { words: [(0, 0); 40], len: 0 } }

    fn push(&mut self, register: u16, word: u32) {
        self.words[usize::from(self.len)] = (register, word);
        self.len += 1;
    }

    /// (context register index, word), in the order taken.
    pub(in crate::gpu::native_pass) fn words(&self) -> &[(u16, u32)] { &self.words[..usize::from(self.len)] }
}

impl std::fmt::Debug for Witness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.debug_list().entries(self.words()).finish() }
}

/// The pass state after its checks, shared by every slot draw of the pass.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_pass) struct CheckedPass {
    extent: (u32, u32),
    viewport: [u32; 6],
    scissor: vk::Rect2D,
    samples: vk::SampleCountFlags,
    depth_clamp: bool,
    controls: [u32; 2],
    zinfo: u32,
    db_render: u32,
    stencil: [u32; 2],
    depth_aspect: bool,
    stencil_aspect: bool,
    witness: Witness,
}

fn raster_samples(control: [u32; 4], zinfo: u32) -> Check<vk::SampleCountFlags> {
    // One sample: the console's single-sample setup. DB_Z_INFO's two bits name the depth surface's sample count.
    if control != [0, 2, 0x0602_0000, 0] { return Err(Refused::state(Refusal::SampleCountUnsupported, "pass.samples")); }
    if zinfo & 0xc != 0 { return Err(Refused::state(Refusal::SampleCountDiffers, "pass.samples")); }
    Ok(vk::SampleCountFlags::TYPE_1)
}

impl SlotPass {
    /// The pass-level checks. `slot_off` when the native pass is not armed, with no field read.
    pub(in crate::gpu::native_pass) fn check(&self) -> Check<CheckedPass> { self.check_armed(armed()) }

    pub(in crate::gpu::native_pass) fn check_armed(&self, armed: bool) -> Check<CheckedPass> {
        if !armed { return Err(Refused::new(SlotRefusal::Off, "")); }
        self.forms.check()?;
        let [width, height] = take(self.extent, "pass.extent")?;
        if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
            return Err(Refused::state(Refusal::ViewportUnavailable, "pass.extent"));
        }
        let extent = (width, height);
        if !take(self.colours_null, "pass.colours")? { return Err(Refused::new(SlotRefusal::ColourWrite, "pass.colours")); }
        let mut witness = Witness::new();
        let clip = take(self.clip, "pass.clip")?;
        if clip & (1 << 22) != 0 { return Err(Refused::state(Refusal::RasterizerDiscardUnsupported, "pass.clip")); }
        if !matches!(clip, 0 | 0x0c00_0000) { return Err(Refused::state(Refusal::ClipUnavailable, "pass.clip")); }
        witness.push(0x204, clip);
        let depth_clamp = part::depth_clamp_of(clip);
        let [zinfo, sinfo] = take(self.depth_words, "pass.depth_words")?;
        witness.push(0x010, zinfo);
        witness.push(0x011, sinfo);
        let samples_words = take(self.samples, "pass.samples")?;
        for (register, word) in SAMPLE_REGISTERS.into_iter().zip(samples_words) { witness.push(register, word); }
        let samples = raster_samples(samples_words, zinfo)?;
        let vte = take(self.vte, "pass.vte")?;
        witness.push(0x206, vte);
        if vte != VTE_DIRECT { return Err(Refused::state(Refusal::ViewportUnavailable, "pass.vte")); }
        let words = take(self.viewport, "pass.viewport")?;
        for (register, word) in (0x10f..=0x114).zip(words) { witness.push(register, word); }
        let (viewport, approximated) = part::viewport_of(vte, words, extent);
        if approximated { return Err(Refused::state(Refusal::ViewportUnavailable, "pass.viewport")); }
        let scissors = take(self.scissors, "pass.scissors")?;
        for (base, (top_left, bottom_right)) in [0x00c, 0x081, 0x090, 0x094].into_iter().zip(scissors) {
            witness.push(base, top_left);
            witness.push(base + 1, bottom_right);
        }
        let (x0, y0, x1, y1) = part::scissor_of(scissors, samples_words[1] & 2 != 0, extent);
        if x1 <= x0 || y1 <= y0 { return Err(Refused::state(Refusal::Target, "pass.scissors")); }
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: x0, y: y0 },
            extent: vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 },
        };
        let controls @ [dctl, sctl] = take(self.controls, "pass.controls")?;
        witness.push(0x200, dctl);
        witness.push(0x10b, sctl);
        let db_render = take(self.db_render, "pass.db_render")?;
        witness.push(0x000, db_render);
        if db_render != 0 { return Err(Refused::state(Refusal::ClearSubstitution, "pass.db_render")); }
        if !take(self.sample_mask_reset, "pass.sample_mask")? {
            return Err(Refused::state(Refusal::SampleMaskUnread, "pass.sample_mask"));
        }
        if !take(self.alpha_to_coverage_reset, "pass.alpha_to_coverage")? {
            return Err(Refused::state(Refusal::AlphaCoverageUnread, "pass.alpha_to_coverage"));
        }
        let stencil = if part::stencil_consumed(dctl, sctl) {
            let words = take(self.stencil, "pass.stencil").map_err(|refused| Refused { reason: SlotRefusal::StencilUnproven, ..refused })?;
            witness.push(0x10c, words[0]);
            witness.push(0x10d, words[1]);
            words
        } else {
            [0; 2]
        };
        let format = tables::depth_format(zinfo & 3, sinfo & 1 != 0)
            .map_err(|_| Refused::state(Refusal::Target, "pass.depth_words"))?;
        let aspects = crate::gpu::native_frame::images::vkformat::image_aspects(format);
        if !aspects.contains(vk::ImageAspectFlags::DEPTH) { return Err(Refused::state(Refusal::Target, "pass.depth_words")); }
        Ok(CheckedPass {
            extent, viewport, scissor, samples, depth_clamp, controls, zinfo, db_render, stencil,
            depth_aspect: true, stencil_aspect: aspects.contains(vk::ImageAspectFlags::STENCIL), witness,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The draw

/// NUM_INSTANCES, the start instance (the word the vertex header's instance location names) and the vertex offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SlotArgs {
    pub instances: u32,
    pub start_instance: u32,
    pub base_vertex: i32,
}

/// The colour state the draw's material set: CB_TARGET_MASK (0x08e) and the blend-enable bit of each colour slot's
/// CB_BLEND control (context 0x1e0 to 0x1e7, bit 30). A depth-only pass needs both zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SlotColour {
    pub target_mask: u32,
    pub blend_enable: u8,
}

/// The pair as the game's stage headers name it (the draw's own program headers, read at the guard). The store's entry is
/// named by the headers' resolution (`SlotStore::resolve`); the capture's pair id is not a game value and is not carried
/// (ACK-P3A-PAIRID, option 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SlotPair {
    pub vs: PacketHeader,
    pub ps: Option<PacketHeader>,
}

/// The SH user-data words the draw saw, each a proven record word or none (unseeded, or not a plain write): the vertex
/// stage's GS_USER_DATA (0x8C + k) and the pixel stage's PS_USER_DATA (0x0C + k), k below 32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ShUser {
    /// `[vertex, pixel]`.
    pub words: [[Option<u32>; 32]; 2],
}

/// The checked words of one slot draw.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct SlotWords {
    pub slot: u8,
    /// `u32[C+0x138]` at the consumer call.
    pub technique: Field<u32>,
    /// `u32[row+0x18]`.
    pub row_flags: Field<u32>,
    /// `u32[E+8]`.
    pub encoder_flags: Field<u32>,
    /// The part is a DynamicVertexData part (`u64[part+0x38] != 0`): its vertex bytes are not proven.
    pub dynamic_vertex: Field<bool>,
    /// The primitive `0xac3580` passes `0x914360`.
    pub primitive: Field<u32>,
    /// `u32[X+0x38]` and `u32[X+0x3c]`: the first index and the index count.
    pub draw_range: Field<[u32; 2]>,
    /// The geometry's index V# the index setter consumed (`geom+8`, `0x9142c0`).
    pub index: Field<[u32; 4]>,
    /// The mesh's 11-V# stream table (`[geom+0x290]`) and its address.
    pub stream: Field<VertexStream>,
    pub args: Field<SlotArgs>,
    /// The root pair the setter `0x9819d0` was given: the address of the per-draw root table.
    pub root: Field<[u32; 2]>,
    /// The SH user-data words the draw saw: the root slot's words are compared with `root` at the bind.
    pub sh: Field<ShUser>,
    /// PA_SU_SC_MODE_CNTL (0x205) the material's raster preset selected.
    pub raster_mode: Field<u32>,
    /// `u8[u64[C+0x68]+0xd86]`: the wireframe override.
    pub wireframe: Field<u8>,
    /// PA_SU_POLY_OFFSET words (0x2df to 0x2e3), read only when the mode word enables an offset.
    pub poly: Field<[u32; 5]>,
    pub colour: Field<SlotColour>,
    /// DB_SHADER_CONTROL (0x203).
    pub shader_control: Field<u32>,
    pub pair: SlotPair,
}

/// A slot draw: its state, arguments and identities. No Vulkan handle is in it.
#[derive(Clone, Debug)]
pub(in crate::gpu::native_pass) struct SlotDraw {
    pub slot: u8,
    pub technique: u32,
    pub draw: Draw,
    pub index: Index,
    pub first_index: u32,
    pub index_count: u32,
    pub args: SlotArgs,
    pub stream: VertexStream,
    pub root: [u32; 2],
    pub sh: Field<ShUser>,
    pub pair: SlotPair,
    pub state: EmitState,
    pub ds: DsRegs,
    pub extent: (u32, u32),
    pub witness: Witness,
}

/// The index buffer's base address of a V#'s words.
fn index_base(words: [u32; 4]) -> u64 { u64::from(words[0]) | (u64::from(words[1] & 0xffff) << 32) }

/// The index range of a V#'s words. The width is the V#'s stride in bytes: 2 or 4. Any other stride is no index width
/// the lowering knows, so it refuses `slot_index_width_unproven`; it is never defaulted.
fn index_of(words: [u32; 4]) -> Check<Index> {
    let width = match (words[1] >> 16) & 0x3fff {
        2 => 2,
        4 => 4,
        _ => return Err(Refused::new(SlotRefusal::IndexWidth, "draw.index")),
    };
    Ok(Index { base: index_base(words), width, count: words[2] })
}

fn polygon_fill(wireframe: u8, mode: u32) -> Check<()> {
    // The title constructor at +0x902350: fill is (1, 2, 2). The wireframe override (line mode) is not lowered.
    match (wireframe != 0, (mode >> 3) & 3, (mode >> 5) & 7, (mode >> 8) & 7) {
        (false, 1, 2, 2) => Ok(()),
        _ => Err(Refused::state(Refusal::PolygonModeUnsupported, "draw.raster_mode")),
    }
}

impl SlotDraw {
    /// The draw from its checked words and the pass. `slot_off` when the native pass is not armed.
    pub(in crate::gpu::native_pass) fn from_words(pass: &CheckedPass, words: &SlotWords) -> Check<Self> {
        Self::from_words_armed(armed(), pass, words)
    }

    pub(in crate::gpu::native_pass) fn from_words_armed(armed: bool, pass: &CheckedPass, w: &SlotWords) -> Check<Self> {
        if !armed { return Err(Refused::new(SlotRefusal::Off, "")); }
        let expected = match w.slot {
            SLOT_0 => return Err(Refused::new(SlotRefusal::Slot0, "slot")),
            SLOT_1 => TECHNIQUE_SLOT_1,
            SLOT_3 => TECHNIQUE_SLOT_3,
            _ => return Err(Refused::new(SlotRefusal::UnknownSlot, "slot")),
        };
        let technique = take(w.technique, "draw.technique")?;
        if technique != expected { return Err(Refused::new(SlotRefusal::Technique, "draw.technique")); }
        // The row's route: the multi path is another form; an inherited index is not a proven binding.
        let multi = take(w.row_flags, "draw.row_flags")? & ROW_MULTI != 0;
        let no_index = take(w.encoder_flags, "draw.encoder_flags")? & ENCODER_NO_INDEX != 0;
        if multi && !no_index { return Err(Refused::new(SlotRefusal::IndirectMulti, "draw.row_flags")); }
        if multi || no_index { return Err(Refused::new(SlotRefusal::BindingUnproven, "draw.index_inherited")); }
        if take(w.dynamic_vertex, "draw.dynamic_vertex")? {
            return Err(Refused::new(SlotRefusal::BindingUnproven, "draw.dynamic_vertex"));
        }
        let primitive = take(w.primitive, "draw.primitive")?;
        if primitive != TRIANGLE_LIST || part::topology_of(primitive).is_none_or(|(_, _, rect)| rect) {
            return Err(Refused::new(SlotRefusal::Topology, "draw.primitive"));
        }
        let [first_index, index_count] = take(w.draw_range, "draw.range")?;
        let index_words = take(w.index, "draw.index")?;
        let index = index_of(index_words)?;
        let bytes = u64::from(index.width);
        if index_count == 0 || index.base == 0 || index.base % bytes != 0
            || first_index.checked_add(index_count).is_none_or(|end| end > index.count)
            || crate::gpu::native_frame::resource_bindings::guest_memory_range(index.base, u64::from(index.count) * bytes).is_none()
        {
            return Err(Refused::new(SlotRefusal::IndexBounds, "draw.index"));
        }
        let stream = take(w.stream, "draw.stream")?;
        if stream.pointer == 0 || stream.vsharp[1] != stream.vsharp[9] || index_base(stream.vsharp[0]) != index.base {
            return Err(Refused::new(SlotRefusal::BindingUnproven, "draw.stream"));
        }
        let args = take(w.args, "draw.args")?;
        if args.instances == 0 { return Err(Refused::state(Refusal::NumInstancesZero, "draw.args")); }
        // The start instance is a user word the vertex header names. With none, nothing carries a start instance.
        match w.pair.vs.instance {
            None => return Err(Refused::new(SlotRefusal::StateUnread, "pair.vs.instance")),
            Some(0) if args.start_instance != 0 => {
                return Err(Refused::new(SlotRefusal::BindingUnproven, "draw.start_instance"));
            }
            Some(_) => {}
        }
        let root = take(w.root, "draw.root")?;
        if root == [0; 2] { return Err(Refused::new(SlotRefusal::BindingUnproven, "draw.root")); }

        let colour = take(w.colour, "draw.colour")?;
        if colour.target_mask != 0 || colour.blend_enable != 0 {
            return Err(Refused::new(SlotRefusal::ColourWrite, "draw.colour"));
        }
        let mode = take(w.raster_mode, "draw.raster_mode")?;
        polygon_fill(take(w.wireframe, "draw.wireframe")?, mode)?;
        let poly = if mode & (3 << 11) != 0 { take(w.poly, "draw.poly")? } else { [0; 5] };
        let shader_control = take(w.shader_control, "draw.shader_control")?;
        let [dctl, sctl] = pass.controls;
        let consumed = part::stencil_consumed(dctl, sctl);
        if consumed && shader_control & 6 != 0 { return Err(Refused::state(Refusal::StencilExportWords, "draw.shader_control")); }
        let ds_regs = DsRegs {
            depth_aspect: pass.depth_aspect, stencil_aspect: pass.stencil_aspect, zinfo: pass.zinfo, dctl,
            db_render: pass.db_render, sctl, refm: pass.stencil[0], refm_bf: pass.stencil[1], shader_control,
            export_tune: false,
        };
        part::ds_decision(&ds_regs, ds_regs.writes()).map_err(|refusal| Refused::state(refusal, "pass.controls"))?;
        let ds = ds_regs.facts();
        let raster = RasterRegs {
            mode, rect: false, prim: primitive, indexed: true, restart_word: 0, dctl, sctl,
            z_test: ds.z_test, z_write: ds.z_write, refm: ds.refm, refm_bf: ds.refm_bf, poly, depth_clear: 0, eq_bias: None,
        }.facts();
        let seven = GameFixed {
            sample_mask: Some([!0; 2]), alpha_to_coverage: Some(false), alpha_to_one: Some(false),
            // No colour attachment: a logic op has no result to change.
            logic_rop: Some(0xcc), depth_clip: Some(!pass.depth_clamp), depth_bounds_off: dctl & 8 == 0,
        }.checked(pass.depth_clamp).map_err(|refusal| Refused::state(refusal, "pass.fixed"))?;
        let emission = RasterEmission {
            discard: false, polygon: vk::PolygonMode::FILL, line_width: 1.0f32.to_bits(), samples: pass.samples,
        };
        let (topology, _, _) = part::topology_of(primitive).ok_or(Refused::new(SlotRefusal::Topology, "draw.primitive"))?;
        let state = EmitState::from_facts(
            topology, pass.viewport, pass.scissor, &raster, &ds, pass.depth_clamp, &seven, emission,
        );
        let mut witness = pass.witness;
        witness.push(0x205, mode);
        witness.push(0x203, shader_control);
        if mode & (3 << 11) != 0 {
            for (register, word) in (0x2df..=0x2e3).zip(poly) { witness.push(register, word); }
        }
        Ok(Self {
            slot: w.slot, technique, index, first_index, index_count, args, stream, root, sh: w.sh, pair: w.pair, state, ds: ds_regs,
            extent: pass.extent, witness,
            draw: Draw::Expanded(index_count, args.instances, first_index, args.base_vertex, args.start_instance),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// The store

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct StoreLimits {
    pub caps: Capabilities,
    pub max_push: u32,
    pub push_constants: u32,
    /// The ring's uniform block alignment in bytes (`ring::ubo_align`).
    pub ubo_align: u32,
}

/// The native store as the lookup sees it. `LiveStore` is the production one.
pub(in crate::gpu::native_pass) trait SlotStore {
    /// The stage headers' resolution (the registered stages, then the store by their ids).
    fn resolve(&self, vs: PacketHeader, ps: Option<PacketHeader>) -> Result<SealedPair, Refusal>;
    fn objects(&self, handle: u16) -> Option<PreparedObjects>;
    fn lowered(&self, handle: u16) -> Option<Result<&'static Lowered, Refusal>>;
    fn layout(&self, handle: u16) -> Option<&'static [Binding]>;
    /// The translator's spec of resource `id` of the pair's vertex or pixel stage: the V#, T# or S# kind the resolver
    /// must answer for.
    fn res_spec(&self, handle: u16, pixel: bool, id: u16) -> Option<ResSpec>;
    fn limits(&self) -> Option<StoreLimits>;
}

pub(in crate::gpu::native_pass) struct LiveStore;

impl SlotStore for LiveStore {
    fn resolve(&self, vs: PacketHeader, ps: Option<PacketHeader>) -> Result<SealedPair, Refusal> {
        store_client::resolve_at_seal(vs, ps)
    }

    fn objects(&self, handle: u16) -> Option<PreparedObjects> { store_client::objects(handle) }

    fn lowered(&self, handle: u16) -> Option<Result<&'static Lowered, Refusal>> { store_client::plan::lowered(handle) }

    fn layout(&self, handle: u16) -> Option<&'static [Binding]> {
        crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.binding_layout(handle).map(|(_, _, layout)| layout)
    }

    fn res_spec(&self, handle: u16, pixel: bool, id: u16) -> Option<ResSpec> {
        let (vertex, pixel_spec, _) = crate::gpu::vk::try_ctx()?.direct.as_ref()?.store.as_ref()?.binding_layout(handle)?;
        let spec = if pixel { pixel_spec? } else { vertex };
        spec.resources.get(usize::from(id)).copied()
    }

    fn limits(&self) -> Option<StoreLimits> {
        let ctx = crate::gpu::vk::try_ctx()?;
        Some(StoreLimits {
            caps: ctx.direct.as_ref()?.capabilities, max_push: ctx.max_push, push_constants: ctx.limits.max_push_constants_size,
            ubo_align: ring::ubo_align(ctx.limits.min_uniform_buffer_offset_alignment, ctx.limits.min_storage_buffer_offset_alignment) as u32,
        })
    }
}

/// A draw's pair found in the store, with everything the binding needs.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct Stored {
    pub handle: u16,
    pub sealed: SealedPair,
    pub objects: PreparedObjects,
    pub lowered: &'static Lowered,
    pub layout: &'static [Binding],
    pub limits: StoreLimits,
}

impl SlotDraw {
    /// The store entry of the draw's pair, or `slot_pair_unstored`. The stage headers' resolution names the objects (the
    /// close resolves them again and must find the same handle: `slot_pair_differs`). Nothing is read from the guest.
    pub(in crate::gpu::native_pass) fn lookup(&self, store: &(impl SlotStore + ?Sized)) -> Check<Stored> {
        let pair = self.pair;
        let sealed = store.resolve(pair.vs, pair.ps).map_err(|refusal| match refusal {
            Refusal::StoreMiss => Refused::new(SlotRefusal::PairUnstored, "pair"),
            other => Refused::state(other, "pair"),
        })?;
        let unstored = || Refused::new(SlotRefusal::PairUnstored, "pair");
        let objects = store.objects(sealed.handle).ok_or_else(unstored)?;
        let lowered = store.lowered(sealed.handle).ok_or_else(unstored)?
            .map_err(|refusal| Refused::state(refusal, "pair.lowered"))?;
        // A depth-only draw cannot write a resource: the pair must be proven to store nothing.
        if lowered.writes_resource || !lowered.writes.is_some_and(|writes|
            writes.draw_no_address_stores() && writes.write_bits == [0; WRITE_STAGES])
        {
            return Err(Refused::state(Refusal::StageWrites, "pair.writes"));
        }
        let layout = store.layout(sealed.handle).ok_or_else(unstored)?;
        let limits = store.limits().ok_or_else(unstored)?;
        let program = Refused::state(Refusal::ProgramInterface, "pair.objects");
        // The pair has one pipeline layout: its stages share an interface. A push pair has the two-word push constant
        // range; a uniform pair has none (its descriptors carry the block offsets).
        let uniform = lowered.vertex.iface.is_uniform();
        if lowered.pixel.as_ref().is_some_and(|(pixel, _)| pixel.iface.is_uniform() != uniform) { return Err(program); }
        let ranges = objects.interface().push_ranges;
        let range_ok = match (uniform, ranges) {
            (true, []) => true,
            (false, [range]) => range.offset == 0 && range.size == 8 && limits.push_constants >= 8
                && range.stage_flags == (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            _ => false,
        };
        if !range_ok
            || !objects.push || objects.sgpr_pc == uniform
            || objects.set_layout == vk::DescriptorSetLayout::null() || objects.pipeline_layout == vk::PipelineLayout::null()
            || objects.shaders.geometry != vk::ShaderEXT::null()
            || (objects.shaders.fragment != vk::ShaderEXT::null()) != lowered.pixel.is_some()
            || lowered.pixel.is_some() != pair.ps.is_some()
        {
            return Err(program);
        }
        if let Some((_, control)) = &lowered.pixel {
            if *control != sealed.ps_word || *control != self.ds.shader_control {
                return Err(Refused::state(Refusal::ShaderControl, "pair.ps_word"));
            }
        }
        self.state.validate(limits.caps, objects.shaders).map_err(|_| program)?;
        Ok(Stored { handle: sealed.handle, sealed, objects, lowered, layout, limits })
    }
}

// ---------------------------------------------------------------------------------------------
// Bindings

/// A resolver's refusal: the name it gives a miss, a busy lock or an input it cannot prove. The lowering reports it
/// under that name (`SlotRefusal::Resolver`) at `bind.index` or `bind.resource`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ResolveRefusal(pub &'static str);

/// The engine's resources for a draw: the index range's placement and each resource's descriptor. The integration
/// answers these from its R-RES walk, at the close and in one walk (the answers are tied to one batch and one mapping
/// generation). A miss is a refusal by name; the answer never comes from the old core's binds, and a width, size,
/// format or layout is never defaulted.
pub(in crate::gpu::native_pass) trait SlotResolver {
    /// The index buffer binding that holds `index`'s range from its first element. `index.width` is in bytes (2 or 4).
    /// `args` is the draw's own first index and index count: the DRAW_INDEX_OFFSET_2 words 2 and 3 of the dp record's
    /// protected copy, already bounds-checked against the V#'s record count (never the index V#'s word 0).
    fn index(&mut self, index: Index, args: IndexArgs) -> Result<IndexBinding, ResolveRefusal>;
    /// The descriptor and the translator's info words of one resource, from its raw V#, T# or S# words and the spec
    /// the store holds for it (`pixel` names the stage).
    fn resource(&mut self, resource: &LoweredResource, spec: &ResSpec, pixel: bool, raw: &[u32])
        -> Result<(Descriptor, [u32; INFO_DWORDS]), ResolveRefusal>;
}

/// One draw's prepared run: the state its first member binds and its bindings. The SGPR words it points at are in
/// the part's block (`packed`), which the integration uploads once and gives the recorder's `start`.
pub(in crate::gpu::native_pass) struct SlotRun {
    pub state: EmitState,
    pub run: PreparedRun,
    pub handle: u16,
}

impl SlotRun {
    /// Add the run to the part's recorder; it is the run `recorder`'s next ordinal.
    pub(in crate::gpu::native_pass) fn push(self, recorder: &mut PartRecorder) { recorder.push(self.state, self.run); }
}

fn root_slot(cx: &mut Cx<'_>, user_data: u64, count: u8) -> Result<u8, Refusal> {
    if user_data == 0 { return Err(Refusal::Root); }
    let mut table = [0u8; 8];
    cx.copy(user_data.checked_add(UD_DIRECT).ok_or(Refusal::BindRead)?, &mut table, true)?;
    let entry = u64::from_le_bytes(table).checked_add(2 * ROOT_SEMANTIC).ok_or(Refusal::BindRead)?;
    let mut slot = [0u8; 2];
    cx.copy(entry, &mut slot, true)?;
    let slot = u16::from_le_bytes(slot);
    if slot == 0xffff { return Err(Refusal::Root); }
    u8::try_from(slot).ok().filter(|&slot| u16::from(slot) + 2 <= u16::from(count)).ok_or(Refusal::ProgramInterface)
}

/// Append a stage's block to the part's SGPR words. A uniform block starts on the ring's uniform alignment (the upload's
/// base is one too) and takes whole uvec4s; a push block follows the last. Returns the block's first word and index.
fn pack(packed: &mut Vec<u32>, stage: &LoweredStage, words: &[u32], ubo_align: u32) -> Result<(u32, usize), Refusal> {
    let first = stage.block_start(packed.len(), ubo_align);
    first.checked_add(words.len()).filter(|&end| end <= RING_BYTES / 4).ok_or(Refusal::SgprRoomShort)?;
    let padded = first.checked_add(stage.block_words().max(words.len())).filter(|&end| end <= RING_BYTES / 4)
        .ok_or(Refusal::SgprRoomShort)?;
    packed.resize(first, 0);
    packed.extend_from_slice(words);
    packed.resize(padded, 0);
    Ok((first as u32, first))
}

/// What the bind leaves of one draw for the close: where each stage's SGPR block sits in the part's `packed` words
/// (the stage's base word in the part's upload, its first index in `packed`). The close patches the info words there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SlotBound {
    stages: [Option<(u32, usize)>; 2],
    /// The serial of the `SlotEpoch` the draw was bound under (`bind_ordered`); 0 for the unstamped `bind`.
    order: u64,
}

static EPOCH_SERIAL: AtomicU64 = AtomicU64::new(0);

/// A pass's settle epoch, taken from the source before the pass's first source read: every `bind_ordered` of the pass
/// borrows it, so no bind read can precede it. The close consumes it and asks the source once for all the draws' reads;
/// any event the source's history saw after the epoch refuses them. It is `!Send` (`SettleEpoch`), and only the source
/// that gave it can answer for it: another source, or the same one after a newer epoch, refuses as stale.
pub(in crate::gpu::native_pass) struct SlotEpoch {
    epoch: SettleEpoch,
    serial: u64,
    binds: usize,
}

impl SlotEpoch {
    /// `slot_off` when the native pass is not armed: the source is not asked.
    #[allow(dead_code)]
    pub(in crate::gpu::native_pass) fn open(source: &mut dyn SettleSource) -> Check<Self> { Self::open_armed(armed(), source) }

    /// `open` with the pass's armed flag given (the build's own, which has already refused an unarmed pass by name).
    pub(in crate::gpu::native_pass) fn open_armed(armed: bool, source: &mut dyn SettleSource) -> Check<Self> {
        if !armed { return Err(Refused::new(SlotRefusal::Off, "")); }
        let serial = EPOCH_SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(Self { epoch: source.settle_epoch(), serial, binds: 0 })
    }

    /// The draws bound under this epoch so far.
    pub(in crate::gpu::native_pass) fn binds(&self) -> usize { self.binds }
}

impl SlotBound {
    /// The first word of this draw's stage blocks in the part's packed block (the draws' blocks follow each other in draw
    /// order, so a draw's words end where the next draw's begin). None: the draw packed no stage block.
    pub(in crate::gpu::native_pass) fn first_word(&self) -> Option<usize> { self.stages.iter().flatten().map(|stage| stage.1).min() }
}

impl SlotDraw {
    /// Value the draw's guest words at the bind and check the shape of its stages. `mem` is the checked reader; its
    /// reads are logged in `words.reads`, and `words` is kept by the caller to the close, where `settle_words` proves
    /// them and `resolve` takes the descriptors' raw words from it. `packed` is the part's SGPR block, appended to:
    /// the stage blocks go in with their info words zero. Nothing is resolved and no handle is taken here. On a
    /// refusal nothing is left in `words`; `packed` is cut back to its length at entry.
    pub(in crate::gpu::native_pass) fn bind(
        &self, stored: &Stored, mem: &mut dyn GuestWords, words: &mut PartWords, packed: &mut Vec<u32>,
    ) -> Check<SlotBound> {
        let before = packed.len();
        let result = self.bind_stages(stored, mem, words, packed);
        if result.is_err() {
            words.clear();
            packed.truncate(before);
        }
        result
    }

    /// `bind`, under the pass's epoch (`SlotEpoch::open`, taken before this call's first read): the bound draw is stamped
    /// with it and the epoch counts it. The close (`close_draws_ordered`) takes only draws stamped by its own epoch.
    pub(in crate::gpu::native_pass) fn bind_ordered(
        &self, stored: &Stored, mem: &mut dyn GuestWords, words: &mut PartWords, packed: &mut Vec<u32>, epoch: &mut SlotEpoch,
    ) -> Check<SlotBound> {
        let mut bound = self.bind(stored, mem, words, packed)?;
        bound.order = epoch.serial;
        epoch.binds += 1;
        Ok(bound)
    }

    /// The stage's SH user words at its root slot and the next are the root table address the draw was lowered with
    /// (proven record words, compared as the hardware's own user data): unseeded is `root_sh_unread`, another value
    /// `root_sh_differs`.
    fn root_in_sh(&self, pixel: bool, slot: u8) -> Check<()> {
        let unread = || Refused::new(SlotRefusal::RootShUnread, "draw.sh");
        let sh = take(self.sh, "draw.sh").map_err(|_| unread())?;
        let user = &sh.words[usize::from(pixel)];
        let slot = usize::from(slot);
        let (Some(&Some(lo)), Some(&Some(hi))) = (user.get(slot), user.get(slot + 1)) else { return Err(unread()) };
        if [lo, hi] != self.root { return Err(Refused::new(SlotRefusal::RootShDiffers, "draw.sh")); }
        Ok(())
    }

    fn bind_stages(
        &self, stored: &Stored, mem: &mut dyn GuestWords, words: &mut PartWords, packed: &mut Vec<u32>,
    ) -> Check<SlotBound> {
        let interface = |refusal| Refused::state(refusal, "bind");
        let lowered = stored.lowered;
        words.clear();
        let mut tally = Tally::default();
        let headers = [Some((false, &lowered.vertex, self.pair.vs)),
            lowered.pixel.as_ref().zip(self.pair.ps).map(|((stage, _), header)| (true, stage, header))];
        // The start instance word: the vertex header's instance location, as in the run evaluator.
        let location = self.pair.vs.instance.ok_or(Refused::new(SlotRefusal::StateUnread, "pair.vs.instance"))?;
        let instance_word = match location {
            0 => None,
            location => Some(location.checked_sub(GS_USER_DATA).filter(|&k| k < 32)
                .ok_or_else(|| interface(Refusal::ProgramInterface))? as u8),
        };
        if lowered.vertex.base_instance.is_some() && lowered.vertex.base_instance != instance_word {
            return Err(interface(Refusal::ProgramInterface));
        }
        let PartWords { values, reads } = &mut *words;
        let mut cx = Cx { mem, log: reads, tally: &mut tally };
        for (pixel, stage, header) in headers.into_iter().flatten() {
            if !header.complete { return Err(interface(Refusal::HeaderChanged)); }
            if header.user_end() != Some(stage.user_count) { return Err(interface(Refusal::ProgramInterface)); }
            let instance = if pixel { None } else { instance_word };
            let root = if (0..stage.user_count).any(|k| Some(k) != instance) {
                let slot = root_slot(&mut cx, header.root_user, stage.user_count).map_err(interface)?;
                if instance.is_some_and(|k| k == slot || k == slot + 1) { return Err(interface(Refusal::ProgramInterface)); }
                self.root_in_sh(pixel, slot)?;
                Some((slot, self.root))
            } else {
                None
            };
            let user = UserWords { count: stage.user_count, root, instance: instance.map(|k| (k, self.args.start_instance)) };
            evaluate_stage(&mut cx, StageEval { stage, entry: header.entry, user }, values, 0, pixel).map_err(interface)?;
        }
        // The shape check: each stage's layout, its blocks packed, its descriptors named by the recipe. A resource's
        // placement is the close's.
        let ubo_align = stored.limits.ubo_align;
        let mut bound = SlotBound::default();
        for (pixel, stage, _) in headers.into_iter().flatten() {
            let i = usize::from(pixel);
            if matches!(stage.iface, SgprIface::Push { pc } if usize::from(pc) != i * 4)
                || usize::from(stage.descriptors) != 1 + stage.resources.len()
            {
                return Err(interface(Refusal::ProgramInterface));
            }
            let block = words.sgpr(0, pixel).ok_or(interface(Refusal::ProgramInterface))?;
            let (base, at) = pack(packed, stage, block, ubo_align).map_err(interface)?;
            bound.stages[i] = Some((base, at));
            for (index, resource) in stage.resources.iter().enumerate() {
                let (id, raw) = words.descriptor(0, pixel, index).ok_or(interface(Refusal::ProgramInterface))?;
                if id != resource.resource || resource.written || raw.len() != resource.descriptor.len() {
                    return Err(interface(Refusal::ProgramInterface));
                }
            }
            for word in stage.words.iter() {
                if let Src::Info { resource, .. } = word.src
                    && !stage.resources.iter().any(|binding| binding.resource == resource)
                {
                    return Err(interface(Refusal::ProgramInterface));
                }
            }
        }
        Ok(bound)
    }

    /// The close-time half of the binding: the index range and every resource of the draw resolved through
    /// `resolver` (the walk the close began), the descriptors put against the store's layout, the info words patched
    /// into `packed` and the run made. `words` is what the bind kept, already settled (`settle_words`). A T# resource
    /// adds its words to `sampled` (the hazard check's list). A refusal is the lowering's or the resolver's own name.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu::native_pass) fn resolve(
        &self, stored: &Stored, bound: &SlotBound, words: &PartWords, store: &(impl SlotStore + ?Sized),
        resolver: &mut dyn SlotResolver, packed: &mut [u32], sampled: &mut Vec<Tsharp>,
    ) -> Check<SlotRun> {
        let interface = |refusal| Refused::state(refusal, "bind");
        let lowered = stored.lowered;
        let layout = stored.layout;
        let objects = stored.objects;
        let stages = [Some((false, &lowered.vertex)), lowered.pixel.as_ref().map(|(stage, _)| (true, stage))];
        let refused = |field| move |why: ResolveRefusal| Refused::new(SlotRefusal::Resolver(why.0), field);
        let args = IndexArgs { first: self.first_index, count: self.index_count };
        let index_binding = resolver.index(self.index, args).map_err(refused("bind.index"))?;
        let format = if self.index.width == 4 { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 };
        if index_binding.buffer == vk::Buffer::null() || index_binding.format != format
            || index_binding.offset % u64::from(self.index.width) != 0
        {
            return Err(Refused::new(SlotRefusal::BindingUnproven, "bind.index"));
        }
        let mut descriptors = Descriptors::new();
        let mut bases = [0; 2];
        let limit = stored.limits.max_push as usize;
        for (pixel, stage) in stages.into_iter().flatten() {
            let i = usize::from(pixel);
            let (base, at) = bound.stages[i].ok_or(interface(Refusal::ProgramInterface))?;
            bases[i] = base;
            let shader_stage = if pixel { vk::ShaderStageFlags::FRAGMENT } else { vk::ShaderStageFlags::VERTEX };
            let put = |descriptors: &mut Descriptors, descriptor: Descriptor| {
                let kind = match descriptor {
                    Descriptor::Sgpr(_, block) if block.uniform => vk::DescriptorType::UNIFORM_BUFFER,
                    Descriptor::Sgpr(..) | Descriptor::Buffer(..) => vk::DescriptorType::STORAGE_BUFFER,
                    Descriptor::Image(..) => vk::DescriptorType::SAMPLED_IMAGE,
                    Descriptor::Sampler(..) => vk::DescriptorType::SAMPLER,
                };
                if !layout.iter().any(|b| b.slot == descriptor.binding() && b.kind == kind.as_raw() as u32
                    && b.count == 1 && b.stages == shader_stage.as_raw())
                {
                    return Err(interface(Refusal::ProgramInterface));
                }
                descriptors.push(descriptor, limit).map_err(|_| interface(Refusal::ProgramInterface))
            };
            put(&mut descriptors, stage.sgpr_descriptor(base))?;
            for (index, resource) in stage.resources.iter().enumerate() {
                let (id, raw) = words.descriptor(0, pixel, index).ok_or(interface(Refusal::ProgramInterface))?;
                if id != resource.resource || resource.written { return Err(interface(Refusal::ProgramInterface)); }
                let spec = store.res_spec(stored.handle, pixel, id)
                    .ok_or(Refused::state(Refusal::ProgramInterface, "bind.resource"))?;
                let (descriptor, info) = resolver.resource(resource, &spec, pixel, raw).map_err(refused("bind.resource"))?;
                put(&mut descriptors, descriptor)?;
                if matches!(resource.kind, Kind::Image) {
                    if raw.len() != 8 { return Err(interface(Refusal::ProgramInterface)); }
                    sampled.push(Tsharp::decode(raw));
                }
                let dst = at + usize::from(resource.info_dst);
                packed.get_mut(dst..dst + INFO_DWORDS).ok_or(interface(Refusal::ProgramInterface))?.copy_from_slice(&info);
            }
        }
        if descriptors.items().len() != layout.len() { return Err(interface(Refusal::ProgramInterface)); }
        let run = PreparedRun::new(objects.shaders, objects.pipeline_layout, descriptors, bases, !lowered.vertex.iface.is_uniform(), index_binding);
        Ok(SlotRun { state: self.state.clone(), run, handle: stored.handle })
    }
}

/// The settle step of one draw's kept bind reads, at the close (fix 11): the source proves no GPU-ordered write to the
/// ranges is pending, and a re-read finds the bytes the bind saw. The interval's own writes land in guest memory
/// before the close, so the re-read sees them; a draw that logged no read has nothing to settle. Any other answer is
/// `slot_words_unsettled`.
///
/// Before that, every kept read is tested against the pass's own write set (`written`: the depth, stencil and HTILE
/// ranges as (base, len)). The pass's draws and fills are suppressed until the close, so the old core's logs and the
/// re-read cannot see them: a read that overlaps one would be proven on the bytes from before the pass's writes.
/// Overlap is `slot_words_pass_written`; a write set that is not proven (`Err`) is `slot_write_set_unproven`. One check
/// covers the draws and the fills, because every in-pass guest write lies inside the write set.
///
/// The epoch is taken here, after the bind's reads: the source's history cannot see an event between them and this call
/// (the lost epoch). The production close is `close_draws_ordered`; this form is for fixtures and unstamped binds.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::gpu::native_pass) fn settle_words(
    words: &PartWords, mem: &mut dyn GuestWords, source: &mut dyn SettleSource, written: Result<&[(u64, u64)], &'static str>,
) -> Check<()> {
    let unsettled = || Refused::new(SlotRefusal::WordsUnsettled, "bind.words");
    if words.reads.len() == 0 { return Ok(()); }
    let written = written.map_err(|_| Refused::new(SlotRefusal::WriteSetUnproven, "bind.words"))?;
    for (address, bytes) in words.reads.ranges() {
        if written.iter().any(|&range| overlaps((address, bytes.len() as u64), range)) {
            return Err(Refused::new(SlotRefusal::WordsPassWritten, "bind.words"));
        }
    }
    let epoch = source.settle_epoch();
    if source.settled(&words.reads, SpanKind::Point, &epoch) != Settled::Proven { return Err(unsettled()); }
    // The largest read is one group of loads.
    let mut again = [0u8; 64];
    for (address, first) in words.reads.ranges() {
        let again = again.get_mut(..first.len()).ok_or_else(unsettled)?;
        mem.copy(address, again).map_err(|_| unsettled())?;
        if again != first { return Err(unsettled()); }
    }
    Ok(())
}

/// Whether two (base, len) ranges share a byte. An empty range shares none.
fn overlaps(a: (u64, u64), b: (u64, u64)) -> bool {
    let (a_end, b_end) = (u128::from(a.0) + u128::from(a.1), u128::from(b.0) + u128::from(b.1));
    a.1 != 0 && b.1 != 0 && u128::from(a.0) < b_end && u128::from(b.0) < a_end
}

/// One draw as the close sees it: its lowering, what the bind left of it and the pair handle it was lowered under.
pub(in crate::gpu::native_pass) struct CloseDraw<'a> {
    pub draw: &'a SlotDraw,
    pub bound: &'a SlotBound,
    pub words: &'a PartWords,
    pub handle: u16,
}

/// The close of a pass's draws, in packet order. Every draw's kept reads are settled first (a draw refused
/// unsettled never reaches the resolver); then each draw's store entry is looked up again (the handle it was lowered
/// under must be the one found: `slot_pair_differs`) and resolved. `packed` is the part's SGPR block, the info words
/// patched in. Gives the runs in draw order, the T#s the draws sample and each draw's sealed pair as this close's lookup
/// found it (`Stored::sealed`: the pair the run is recorded under, which the key map compares with the bind's).
/// `written` is the pass's write set, which no kept read may overlap (`settle_words`).
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::gpu::native_pass) fn close_draws(
    draws: &[CloseDraw<'_>], store: &(impl SlotStore + ?Sized), resolver: &mut dyn SlotResolver,
    settle: &mut dyn SettleSource, mem: &mut dyn GuestWords, packed: &mut [u32], written: Result<&[(u64, u64)], &'static str>,
) -> Check<(Vec<SlotRun>, Vec<Tsharp>, Vec<SealedPair>)> {
    for draw in draws { settle_words(draw.words, mem, settle, written)?; }
    resolve_all(draws, store, resolver, packed)
}

/// Every draw looked up again and resolved, in packet order (the part of the close after the settle).
fn resolve_all(
    draws: &[CloseDraw<'_>], store: &(impl SlotStore + ?Sized), resolver: &mut dyn SlotResolver, packed: &mut [u32],
) -> Check<(Vec<SlotRun>, Vec<Tsharp>, Vec<SealedPair>)> {
    let mut runs = Vec::with_capacity(draws.len());
    let mut sampled = Vec::new();
    let mut pairs = Vec::with_capacity(draws.len());
    for draw in draws {
        let stored = draw.draw.lookup(store)?;
        if stored.handle != draw.handle { return Err(Refused::new(SlotRefusal::PairDiffers, "pair")); }
        runs.push(draw.draw.resolve(&stored, draw.bound, draw.words, store, resolver, packed, &mut sampled)?);
        pairs.push(stored.sealed);
    }
    Ok((runs, sampled, pairs))
}

/// One kept read handed back through a `Cx`, to copy it into the pass's merged log. Nothing is read from the guest.
struct Kept<'a>(&'a [u8]);

impl GuestWords for Kept<'_> {
    fn copy(&mut self, _address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
        if out.len() != self.0.len() { return Err(GuestCopyError::Fault); }
        out.copy_from_slice(self.0);
        Ok(())
    }

    fn forwarded(&mut self, _address: u64, _guest: u32) -> PacketWord { PacketWord::Unknown }
}

/// Every kept read of every draw in one log, in draw order, bytes as each bind saw them. None: a read the log cannot hold.
fn merged_reads(draws: &[CloseDraw<'_>]) -> Option<ReadLog> {
    let mut log = ReadLog::default();
    let mut tally = Tally::default();
    for draw in draws {
        for (address, bytes) in draw.words.reads.ranges() {
            let mut copy = [0u8; 64];
            let copy = copy.get_mut(..bytes.len())?;
            Cx { mem: &mut Kept(bytes), log: &mut log, tally: &mut tally }.copy(address, copy, true).ok()?;
        }
    }
    Some(log)
}

/// The settle step of a whole pass under its epoch. In order: the epoch covers exactly these draws, each bound under it
/// (`slot_words_unsettled`, field `bind.epoch`: a count or stamp that differs, or a draw with no stage block); no kept read
/// lies in the pass's write set (`slot_words_pass_written`; an unproven write set, `slot_write_set_unproven`); the source
/// is asked once for all the draws' reads against the epoch taken before the first of them (anything else than `Proven` is
/// `slot_words_unsettled` with the source's cause as the field); every range is read again and must hold the bytes the
/// bind saw. The source is never waited on. Draws that read nothing leave nothing to settle, and the source is not asked.
fn settle_pass(
    draws: &[CloseDraw<'_>], mem: &mut dyn GuestWords, source: &mut dyn SettleSource, written: Result<&[(u64, u64)], &'static str>,
    epoch: SlotEpoch,
) -> Check<()> {
    let unsettled = |field| Refused::new(SlotRefusal::WordsUnsettled, field);
    if epoch.binds != draws.len()
        || draws.iter().any(|draw| draw.bound.order != epoch.serial || draw.bound.first_word().is_none())
    {
        return Err(unsettled("bind.epoch"));
    }
    if draws.iter().all(|draw| draw.words.reads.len() == 0) { return Ok(()); }
    let written = written.map_err(|_| Refused::new(SlotRefusal::WriteSetUnproven, "bind.words"))?;
    for draw in draws {
        for (address, bytes) in draw.words.reads.ranges() {
            if written.iter().any(|&range| overlaps((address, bytes.len() as u64), range)) {
                return Err(Refused::new(SlotRefusal::WordsPassWritten, "bind.words"));
            }
        }
    }
    let log = merged_reads(draws).ok_or_else(|| unsettled("bind.words"))?;
    if let Settled::Unknown(cause) = source.settled(&log, SpanKind::Point, &epoch.epoch) { return Err(unsettled(cause)); }
    // The largest read is one group of loads.
    let mut again = [0u8; 64];
    for draw in draws {
        for (address, first) in draw.words.reads.ranges() {
            let again = again.get_mut(..first.len()).ok_or_else(|| unsettled("bind.words"))?;
            mem.copy(address, again).map_err(|_| unsettled("bind.words"))?;
            if again != first { return Err(unsettled("bind.words")); }
        }
    }
    Ok(())
}

/// `close_draws` under the pass's epoch (`SlotEpoch`, taken before the first bind and consumed here): `settle_pass`
/// settles every draw's kept reads at once, and only then is any draw looked up or resolved, in packet order. `draws` must
/// be exactly the draws bound with `bind_ordered` under `epoch`, each with the `words` it bound into. Gives the runs,
/// the sampled T#s and each draw's sealed pair, as `close_draws` does.
#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_pass) fn close_draws_ordered(
    draws: &[CloseDraw<'_>], store: &(impl SlotStore + ?Sized), resolver: &mut dyn SlotResolver,
    settle: &mut dyn SettleSource, mem: &mut dyn GuestWords, packed: &mut [u32], written: Result<&[(u64, u64)], &'static str>,
    epoch: SlotEpoch,
) -> Check<(Vec<SlotRun>, Vec<Tsharp>, Vec<SealedPair>)> {
    settle_pass(draws, mem, settle, written, epoch)?;
    resolve_all(draws, store, resolver, packed)
}

// ---------------------------------------------------------------------------------------------
// The held list

/// Record one slot draw into the held list through the part's recorder: the first draw of a run binds (shaders,
/// state delta, descriptors, push bases, index); later draws of the run add one draw op. `run` is the ordinal the
/// run was pushed at. False, with nothing recorded, for a run the recorder does not have or when not armed.
///
/// # Safety
/// `device` is the shimmed device for `cb`, and this thread has claimed `cb` (`defer::claim`) with room reserved for
/// the part, as `PartRecorder::issue` requires.
pub(in crate::gpu::native_pass) unsafe fn append(
    recorder: &mut PartRecorder, cb: vk::CommandBuffer, device: &ash::Device, direct: &Device, run: usize, draw: &SlotDraw,
    price: &mut C2Price,
) -> bool {
    unsafe { append_armed(armed(), recorder, cb, device, direct, run, draw, price) }
}

#[allow(clippy::too_many_arguments)]
unsafe fn append_armed(
    armed: bool, recorder: &mut PartRecorder, cb: vk::CommandBuffer, device: &ash::Device, direct: &Device, run: usize,
    draw: &SlotDraw, price: &mut C2Price,
) -> bool {
    if !armed { return false; }
    unsafe { recorder.issue(cb, device, direct, run, draw.draw, price) }
}


#[cfg(test)]
mod tests {
    use super::*;
    use super::super::bindings::tests::{ENTRY, Memory, ROOT, START, family_memory};
    use super::super::emit::Viewport;
    use super::super::plan::{Kind, family};
    use super::super::record_tests::title;
    use super::super::ring::Uploaded;
    use super::super::shaders::GraphicsShaders;
    use super::super::bindings::ReadLog;
    use super::super::store_client::SettleEpoch;
    use crate::gpu::vk::defer;
    use ash::{ext, vk::Handle};

    const CAPS: Capabilities = Capabilities {
        geometry_shader: true, depth_bounds: true, depth_clamp: true, depth_bias_clamp: true, depth_clip: true,
        alpha_to_one: true, logic_op: true, max_indirect_count: 64, draw_indirect_first_instance: true,
        fill_mode_non_solid: true, wide_lines: true, legacy_vertex_attributes: false, depth_range_unrestricted: true, depth_clip_control: false, provoking_last: false, depth_clamp_control: false, list_restart: false, index_uint8: false, depth_bias_float: false, large_points: false, point_size_range: [1.0, 1.0], line_bresenham: false, line_rectangular: false,
        ..Capabilities::OFF
    };
    const INDEX_BASE: u64 = 0x4_0010_0000;
    const USER_DATA: u64 = 0x50_0000;
    const SLOT_TABLE: u64 = 0x51_0000;
    const MODE: u32 = 0x24a;

    fn bits(values: [f32; 6]) -> [u32; 6] { values.map(f32::to_bits) }

    fn pass() -> SlotPass {
        let rect = (0u32, 0x0400_0400u32);
        SlotPass {
            forms: PassForms { slot0: title(0), fade_walks: title(0), optional_drawers: title(0), indirect_multi: title(0) },
            extent: title([1024, 1024]),
            colours_null: title(true),
            clip: title(0),
            vte: title(VTE_DIRECT),
            viewport: title(bits([512.0, 512.0, -512.0, 512.0, 1.0, 0.0])),
            scissors: title([rect; 4]),
            depth_words: title([3, 0]),
            // Z test and write, GREATER_OR_EQUAL: the reversed-Z depth the pass clears to 0.
            controls: title([0x66, 0]),
            stencil: unread("pass.stencil"),
            db_render: title(0),
            samples: title([0, 2, 0x0602_0000, 0]),
            sample_mask_reset: title(true),
            alpha_to_coverage_reset: title(true),
        }
    }

    fn checked() -> CheckedPass { pass().check_armed(true).unwrap() }

    fn header(root_user: u64) -> PacketHeader {
        PacketHeader {
            entry: ENTRY, root_user, pair_count: 0, pairs_matched: 0, hash: 7, complete: true, instance: Some(GS_USER_DATA + 2),
            wave: Some(64), inputs: None, colors: None, early: None, user_end_plus_one: std::num::NonZeroU8::new(4),
        }
    }

    fn index_words() -> [u32; 4] { [INDEX_BASE as u32, (INDEX_BASE >> 32) as u32 | 0x4_0000, 256, 0] }

    fn stream() -> VertexStream {
        let mut vsharp = [[0u32; 4]; 11];
        vsharp[0] = index_words();
        vsharp[1] = [9, 8, 7, 6];
        vsharp[9] = [9, 8, 7, 6];
        VertexStream { vsharp, pointer: 0x6000_0000 }
    }

    fn words() -> SlotWords {
        SlotWords {
            slot: SLOT_1,
            technique: title(TECHNIQUE_SLOT_1),
            row_flags: title(0),
            encoder_flags: title(0),
            dynamic_vertex: title(false),
            primitive: title(TRIANGLE_LIST),
            draw_range: title([6, 30]),
            index: title(index_words()),
            stream: title(stream()),
            args: title(SlotArgs { instances: 2, start_instance: START, base_vertex: 0 }),
            root: title([ROOT as u32, (ROOT >> 32) as u32]),
            sh: title(sh_user()),
            raster_mode: title(MODE),
            wireframe: title(0),
            poly: unread("draw.poly"),
            colour: title(SlotColour { target_mask: 0, blend_enable: 0 }),
            shader_control: title(0),
            pair: SlotPair { vs: header(USER_DATA), ps: None },
        }
    }

    /// The SH user words of the fixture draw: the root slot 0 holds the root table address, the instance word (k = 2) the
    /// start instance.
    fn sh_user() -> ShUser {
        let mut words = [[None; 32]; 2];
        words[0][..3].copy_from_slice(&[Some(ROOT as u32), Some((ROOT >> 32) as u32), Some(START)]);
        ShUser { words }
    }

    fn unread<T>(name: &'static str) -> Field<T> { Field::unreadable(name, "fixture_missing", 0x123) }

    fn draw(words: &SlotWords) -> Check<SlotDraw> { SlotDraw::from_words_armed(true, &checked(), words) }

    fn refusal<T>(result: Check<T>) -> &'static str {
        match result {
            Err(refused) => refused.name(),
            Ok(_) => panic!("the lowering was not refused"),
        }
    }

    fn refused(f: impl FnOnce(&mut SlotWords)) -> Refused {
        let mut w = words();
        f(&mut w);
        draw(&w).err().expect("the lowering was not refused")
    }

    fn with(f: impl FnOnce(&mut SlotWords)) -> &'static str { refused(f).name() }

    fn layout() -> &'static [Binding] {
        let stage = family::stage();
        let storage = vk::DescriptorType::STORAGE_BUFFER.as_raw() as u32;
        let vertex = vk::ShaderStageFlags::VERTEX.as_raw();
        let mut rows = vec![Binding { slot: stage.sgpr_binding, kind: storage, count: 1, stages: vertex }];
        rows.extend(stage.resources.iter().map(|resource| {
            assert_eq!(resource.kind, Kind::Buffer);
            Binding { slot: resource.binding, kind: storage, count: 1, stages: vertex }
        }));
        Box::leak(rows.into_boxed_slice())
    }

    fn objects() -> PreparedObjects {
        PreparedObjects::plain(
            GraphicsShaders { vertex: vk::ShaderEXT::from_raw(0x11), geometry: vk::ShaderEXT::null(), fragment: vk::ShaderEXT::null() },
            vk::DescriptorSetLayout::from_raw(100), vk::PipelineLayout::from_raw(101), 1, true, true,
        )
    }

    struct Store {
        miss: bool,
        unstored: bool,
        lowered: &'static Lowered,
        layout: &'static [Binding],
    }

    impl Store {
        fn new() -> Self {
            Self { miss: false, unstored: false, lowered: Box::leak(Box::new(family::lowered())), layout: layout() }
        }
    }

    impl SlotStore for Store {
        fn resolve(&self, _: PacketHeader, _: Option<PacketHeader>) -> Result<SealedPair, Refusal> {
            if self.miss { return Err(Refusal::StoreMiss); }
            let receipt = store_client::StageReceipt { address_slot: 1, version_index: std::num::NonZeroU16::new(1).unwrap() };
            Ok(SealedPair { handle: 3, vs: receipt, ps: None, ps_word: 0 })
        }
        fn objects(&self, handle: u16) -> Option<PreparedObjects> { (handle == 3 && !self.unstored).then(objects) }
        fn lowered(&self, handle: u16) -> Option<Result<&'static Lowered, Refusal>> { (handle == 3).then_some(Ok(self.lowered)) }
        fn layout(&self, handle: u16) -> Option<&'static [Binding]> { (handle == 3).then_some(self.layout) }
        fn res_spec(&self, handle: u16, _: bool, _: u16) -> Option<ResSpec> {
            (handle == 3).then_some(ResSpec::Buffer { format: 4, dst_sel: 0xfac })
        }
        fn limits(&self) -> Option<StoreLimits> { Some(StoreLimits { caps: CAPS, max_push: 32, push_constants: 128, ubo_align: 64 }) }
    }

    struct Resolver {
        misses: bool,
        resolved: usize,
        /// The index calls and the specs the resources were asked with.
        indexes: Vec<Index>,
        /// The args each index call carried.
        args: Vec<IndexArgs>,
        specs: Vec<ResSpec>,
        /// The index binding to give: the offset, the buffer and the format (None: the width's own).
        index_offset: u64,
        index_buffer: u64,
        index_format: Option<vk::IndexType>,
        index_miss: bool,
    }

    impl Resolver {
        fn new() -> Self {
            Self { misses: false, resolved: 0, indexes: Vec::new(), args: Vec::new(), specs: Vec::new(), index_offset: 32, index_buffer: 12,
                index_format: None, index_miss: false }
        }

        fn missing() -> Self { Self { misses: true, ..Self::new() } }
    }

    impl SlotResolver for Resolver {
        fn index(&mut self, index: Index, args: IndexArgs) -> Result<IndexBinding, ResolveRefusal> {
            self.indexes.push(index);
            self.args.push(args);
            if self.index_miss { return Err(ResolveRefusal("fixture_index_miss")); }
            let format = self.index_format.unwrap_or(if index.width == 4 { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 });
            Ok(IndexBinding { buffer: vk::Buffer::from_raw(self.index_buffer), offset: self.index_offset, format })
        }

        fn resource(&mut self, resource: &LoweredResource, spec: &ResSpec, _: bool, raw: &[u32])
            -> Result<(Descriptor, [u32; INFO_DWORDS]), ResolveRefusal>
        {
            if self.misses { return Err(ResolveRefusal("fixture_resource_miss")); }
            self.resolved += 1;
            self.specs.push(*spec);
            assert_eq!(raw.len(), 4);
            let info = vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(99), offset: 0, range: 512 };
            Ok((Descriptor::Buffer(resource.binding, info), [10 * self.resolved as u32, 20, 30, 40]))
        }
    }

    /// The settle source a test scripts: the answer it gives and how often it was asked.
    struct Settle {
        answer: Settled,
        calls: usize,
    }

    impl SettleSource for Settle {
        fn settle_epoch(&mut self) -> SettleEpoch { SettleEpoch::new(1) }

        fn settled(&mut self, log: &ReadLog, span: SpanKind, _: &SettleEpoch) -> Settled {
            assert!(log.len() > 0, "a draw that read nothing has nothing to settle");
            assert_eq!(span, SpanKind::Point);
            self.calls += 1;
            self.answer
        }
    }

    fn memory() -> Memory {
        let mut memory = family_memory();
        memory.put64(USER_DATA, SLOT_TABLE);
        memory.put16(SLOT_TABLE + 2, 0);
        memory
    }

    /// The bind then the close's resolve of one draw, in the part's block that already holds one word.
    fn bound(draw: &SlotDraw) -> (Check<SlotRun>, Vec<u32>, Memory) {
        let stored = draw.lookup(&Store::new()).unwrap();
        let mut memory = memory();
        let mut packed = vec![0xaaaa];
        let mut words = PartWords::default();
        let result = draw.bind(&stored, &mut memory, &mut words, &mut packed).and_then(|bound| {
            draw.resolve(&stored, &bound, &words, &Store::new(), &mut Resolver::new(), &mut packed, &mut Vec::new())
        });
        (result, packed, memory)
    }

    #[test]
    fn a_slot_1_draw_lowers_from_its_words() {
        let draw = draw(&words()).unwrap();
        assert_eq!((draw.slot, draw.technique), (SLOT_1, 0));
        assert_eq!(draw.draw, Draw::Expanded(30, 2, 6, 0, START));
        assert_eq!((draw.index.base, draw.index.width, draw.index.count), (INDEX_BASE, 4, 256));
        assert_eq!((draw.first_index, draw.index_count, draw.root), (6, 30, [ROOT as u32, 0]));
        let state = &draw.state;
        let (viewport, approximated) = part::viewport_of(VTE_DIRECT, bits([512.0, 512.0, -512.0, 512.0, 1.0, 0.0]), (1024, 1024));
        assert!(!approximated);
        assert_eq!(state.viewport, Viewport(viewport));
        assert_eq!((state.scissor.offset.x, state.scissor.extent.width, state.scissor.extent.height), (0, 1024, 1024));
        assert_eq!(state.topology, vk::PrimitiveTopology::TRIANGLE_LIST);
        assert_eq!((state.cull, state.front), (vk::CullModeFlags::BACK, vk::FrontFace::COUNTER_CLOCKWISE));
        assert_eq!((state.depth_test, state.depth_write, state.depth_compare), (true, true, vk::CompareOp::GREATER_OR_EQUAL));
        assert_eq!((state.stencil_test, state.color_count, state.samples), (false, 0, vk::SampleCountFlags::TYPE_1));
        assert_eq!((state.depth_bias_enable, state.polygon_mode, state.rasterizer_discard), (false, vk::PolygonMode::FILL, false));
        assert!(state.colors.iter().all(|slot| !slot.enable && slot.write_mask.is_empty()));
        // The words the old core's live registers can be compared with.
        let registers: Vec<u16> = draw.witness.words().iter().map(|&(register, _)| register).collect();
        assert!(registers.starts_with(&[0x204, 0x010, 0x011]) && registers.ends_with(&[0x205, 0x203]), "{registers:x?}");
        assert!(draw.witness.words().contains(&(0x205, MODE)));
    }

    #[test]
    fn slot_3_takes_technique_0xc_and_a_polygon_offset_takes_its_proven_words() {
        let mut w = words();
        w.slot = SLOT_3;
        assert_eq!(refusal(draw(&w)), "slot_technique_differs");
        w.technique = title(TECHNIQUE_SLOT_3);
        w.raster_mode = title(MODE | 1 << 11);
        assert_eq!(refusal(draw(&w)), "slot_state_unread");
        w.poly = title([0.0f32.to_bits(), 32.0f32.to_bits(), 3.0f32.to_bits(), 0, 0]);
        let draw = draw(&w).unwrap();
        assert_eq!(draw.slot, SLOT_3);
        assert_eq!((draw.state.depth_bias_enable, draw.state.depth_bias), (true, [3.0f32.to_bits(), 0, 2.0f32.to_bits()]));
        assert!(draw.witness.words().contains(&(0x2e0, 32.0f32.to_bits())));
    }

    #[test]
    fn the_pass_inventory_keeps_every_other_form_old() {
        let forms = |f: fn(&mut PassForms)| {
            let mut pass = pass();
            f(&mut pass.forms);
            refusal(pass.check_armed(true))
        };
        assert_eq!(forms(|f| f.slot0 = title(1)), "slot0_unsupported");
        assert_eq!(forms(|f| f.fade_walks = title(2)), "fade_walk_unsupported");
        assert_eq!(forms(|f| f.optional_drawers = title(1)), "optional_drawer_unsupported");
        assert_eq!(forms(|f| f.indirect_multi = title(3)), "indirect_multi_unsupported");
        assert_eq!(forms(|f| f.fade_walks = unread("forms.fade_walks")), "slot_state_unread");
        // The first form in the game's order names the refusal.
        assert_eq!(forms(|f| { f.slot0 = title(1); f.fade_walks = title(1); }), "slot0_unsupported");
    }

    #[test]
    fn a_row_outside_slots_1_and_3_or_off_the_offset_route_refuses_by_name() {
        assert_eq!(with(|w| w.slot = SLOT_0), "slot0_unsupported");
        assert_eq!(with(|w| w.slot = 2), "slot_unknown");
        assert_eq!(with(|w| w.technique = title(0xa)), "slot_technique_differs");
        assert_eq!(with(|w| w.row_flags = title(ROW_MULTI)), "indirect_multi_unsupported");
        assert_eq!(with(|w| w.row_flags = title(ROW_MULTI | 1)), "indirect_multi_unsupported");
        // The index setter did not run: the draw uses whichever buffer the encoder last bound.
        assert_eq!(with(|w| w.encoder_flags = title(ENCODER_NO_INDEX)), "slot_binding_unproven");
        assert_eq!(with(|w| { w.row_flags = title(ROW_MULTI); w.encoder_flags = title(ENCODER_NO_INDEX); }), "slot_binding_unproven");
        assert_eq!(with(|w| w.dynamic_vertex = title(true)), "slot_binding_unproven");
        assert_eq!(with(|w| w.primitive = title(5)), "slot_topology_unsupported");
        assert_eq!(with(|w| w.draw_range = title([250, 7])), "slot_index_bounds");
        assert_eq!(with(|w| w.draw_range = title([0, 0])), "slot_index_bounds");
        assert_eq!(with(|w| w.index = title([0, 0x4_0000, 256, 0])), "slot_index_bounds");
        assert_eq!(with(|w| w.stream = title(VertexStream { pointer: 0, ..stream() })), "slot_binding_unproven");
        assert_eq!(with(|w| w.root = title([0, 0])), "slot_binding_unproven");
        assert_eq!(with(|w| w.args = title(SlotArgs { instances: 0, start_instance: START, base_vertex: 0 })), "num_instances_zero");
        assert_eq!(with(|w| w.pair.vs.instance = Some(0)), "slot_binding_unproven");
        assert_eq!(with(|w| w.pair.vs.instance = None), "slot_state_unread");
        assert_eq!(with(|w| w.wireframe = title(1)), "polygon_mode_unsupported");
    }

    #[test]
    fn an_unread_or_wrongly_sourced_word_is_slot_state_unread() {
        assert_eq!(with(|w| w.technique = unread("draw.technique")), "slot_state_unread");
        assert_eq!(refused(|w| w.index = unread("draw.index")).field, "draw.index");
        assert_eq!(with(|w| w.stream = unread("draw.stream")), "slot_state_unread");
        assert_eq!(with(|w| w.raster_mode = unread("draw.raster_mode")), "slot_state_unread");
        assert_eq!(with(|w| w.shader_control = unread("draw.shader_control")), "slot_state_unread");
        // A header-pair or indirect-publication source is not a proof for these words.
        let wrong = Field::Read {
            value: [6u32, 30], class: Class::HeaderPair,
            version: Version::HeaderPair(crate::gpu::native_pass::readers::ProgramOrigin { header: 1, from: 1, through: 2 }),
        };
        let wrong_source = refused(|w| w.draw_range = wrong);
        assert_eq!((wrong_source.name(), wrong_source.field), ("slot_state_unread", "draw.range"));
        // Reaching card words are accepted.
        let mut w = words();
        w.root = Field::Read { value: [ROOT as u32, 0], class: Class::CardData, version: Version::Reaching { mapping: 1, generation: 2 } };
        assert!(draw(&w).is_ok());
    }

    #[test]
    fn colour_writes_and_blend_must_be_proven_off() {
        assert_eq!(with(|w| w.colour = title(SlotColour { target_mask: 0xf, blend_enable: 0 })), "slot_colour_write");
        assert_eq!(with(|w| w.colour = title(SlotColour { target_mask: 0, blend_enable: 1 })), "slot_colour_write");
        assert_eq!(with(|w| w.colour = unread("draw.colour")), "slot_state_unread");
        let mut p = pass();
        p.colours_null = title(false);
        assert_eq!(refusal(p.check_armed(true)), "slot_colour_write");
        p.colours_null = unread("pass.colours");
        assert_eq!(refusal(p.check_armed(true)), "slot_state_unread");
    }

    #[test]
    fn stencil_words_are_needed_only_when_the_stencil_test_consumes_them() {
        let mut p = pass();
        // A stencil surface, and the stencil test on with a function and operations that change the result.
        p.depth_words = title([3, 1]);
        p.controls = title([0x67, 0x1]);
        assert_eq!(refusal(p.check_armed(true)), "slot_stencil_unproven");
        p.stencil = title([0x00ff_ff01, 0x00ff_ff01]);
        let pass = p.check_armed(true).unwrap();
        let mut w = words();
        let draw = SlotDraw::from_words_armed(true, &pass, &w).unwrap();
        assert!(draw.state.stencil_test);
        assert_eq!(draw.state.stencil[0].reference, 1);
        // The export tune's bits in the shader control change what the reference means.
        w.shader_control = title(2);
        assert_eq!(refusal(SlotDraw::from_words_armed(true, &pass, &w)), "stencil_export_words");
        // The depth-only fixture has no stencil test: an unread stencil is not consulted.
        assert!(draw_ok());
    }

    fn draw_ok() -> bool { draw(&words()).is_ok() }

    #[test]
    fn the_pass_state_it_inherits_is_checked_before_any_draw() {
        let with = |f: fn(&mut SlotPass)| { let mut p = pass(); f(&mut p); refusal(p.check_armed(true)) };
        assert_eq!(with(|p| p.clip = title(1 << 22)), "rasterizer_discard_unsupported");
        assert_eq!(with(|p| p.clip = title(0x0400_0000)), "depth_clip");
        assert_eq!(with(|p| p.vte = title(0)), "viewport_uncompared");
        assert_eq!(with(|p| p.viewport = unread("pass.viewport")), "slot_state_unread");
        assert_eq!(with(|p| p.db_render = title(1)), "clear_substitution");
        assert_eq!(with(|p| p.samples = title([0, 2, 0x0602_0000, 1])), "sample_count_unsupported");
        assert_eq!(with(|p| p.depth_words = title([0, 0])), "target_differs");
        assert_eq!(with(|p| p.sample_mask_reset = title(false)), "sample_mask_unread");
    }

    #[test]
    fn a_draw_must_test_depth_and_write_it() {
        let lowered = |controls: [u32; 2]| {
            let mut p = pass();
            p.controls = title(controls);
            SlotDraw::from_words_armed(true, &p.check_armed(true).unwrap(), &words())
        };
        // No depth or stencil test: no target. A test without a write: the draw changes nothing.
        assert_eq!(refusal(lowered([0x60, 0])), "target_differs");
        assert_eq!(refusal(lowered([0x62, 0])), "no_ds_effect");
        assert!(lowered([0x66, 0]).is_ok());
    }

    #[test]
    fn a_pair_with_no_store_entry_refuses_by_name() {
        let draw = draw(&words()).unwrap();
        let stored = draw.lookup(&Store::new()).unwrap();
        assert_eq!((stored.handle, stored.objects.shaders.vertex), (3, vk::ShaderEXT::from_raw(0x11)));
        assert_eq!(refusal(draw.lookup(&Store { miss: true, ..Store::new() })), "slot_pair_unstored");
        // The headers resolve to a handle the store holds no objects for: unstored (the stage headers' resolution is the
        // only key; the capture has no pair id any more).
        assert_eq!(refusal(draw.lookup(&Store { unstored: true, ..Store::new() })), "slot_pair_unstored");
        // A pair whose recipe reads a pixel stage the draw has none of, or that may write, is not lowered.
        let mut lowered = family::lowered();
        lowered.writes_resource = true;
        assert_eq!(refusal(draw.lookup(&Store { lowered: Box::leak(Box::new(lowered)), ..Store::new() })), "c2:stage_writes");
    }

    #[test]
    fn bindings_come_from_the_roots_words_and_the_guests_chain() {
        let draw = draw(&words()).unwrap();
        let (run, packed, memory) = bound(&draw);
        let run = run.unwrap();
        assert_eq!(run.handle, 3);
        // The part's block: the first word already there, then the stage's 31 words from the evaluator.
        assert_eq!(packed.len(), 1 + 31);
        assert_eq!(packed[0], 0xaaaa);
        assert_eq!(&packed[1..4], &[ROOT as u32, (ROOT >> 32) as u32, START]);
        assert_eq!(&packed[1 + 21..1 + 25], &[10, 20, 30, 40]);
        assert_eq!(&packed[1 + 25..1 + 29], &[20, 20, 30, 40]);
        assert_eq!((packed[1 + 29], packed[1 + 30]), (ENTRY as u32, (ENTRY >> 32) as u32));
        // Root slot table (2 reads) plus the family recipe's 7 reads.
        assert_eq!(memory.copies, 2 + 7);
        assert_eq!(run.state, draw.state);
    }

    #[test]
    fn the_roots_sh_words_must_be_the_root_the_draw_was_lowered_with() {
        // The bind compares the SH user words at the root slot (and the next) with the root table address, per stage.
        let bind = |change: &dyn Fn(&mut SlotWords)| {
            let mut w = words();
            change(&mut w);
            let draw = draw(&w).unwrap();
            let stored = draw.lookup(&Store::new()).unwrap();
            draw.bind(&stored, &mut memory(), &mut PartWords::default(), &mut Vec::new()).err().map(|r| (r.name(), r.field))
        };
        let sh = |edit: &dyn Fn(&mut [[Option<u32>; 32]; 2])| { let mut words = sh_user().words; edit(&mut words); title(ShUser { words }) };
        assert_eq!(bind(&|_| ()), None, "the proven words are the root: nothing changes");
        assert_eq!(bind(&|w| w.sh = sh(&|x| x[0][0] = Some(ROOT as u32 + 8))), Some(("root_sh_differs", "draw.sh")));
        assert_eq!(bind(&|w| w.sh = sh(&|x| x[0][1] = Some(1))), Some(("root_sh_differs", "draw.sh")));
        // An unseeded word, or no proven SH words at all, is unread (never a default of zero).
        assert_eq!(bind(&|w| w.sh = sh(&|x| x[0][0] = None)), Some(("root_sh_unread", "draw.sh")));
        assert_eq!(bind(&|w| w.sh = sh(&|x| x[0][1] = None)), Some(("root_sh_unread", "draw.sh")));
        assert_eq!(bind(&|w| w.sh = unread("draw.sh")), Some(("root_sh_unread", "draw.sh")));
        // The pixel stage's words are not the vertex stage's: a wrong pixel row changes nothing for a vertex-only pair.
        assert_eq!(bind(&|w| w.sh = sh(&|x| x[1][0] = Some(5))), None);
        assert_eq!(SlotRefusal::RootShUnread.name(), "root_sh_unread");
        assert_eq!(SlotRefusal::RootShDiffers.name(), "root_sh_differs");
    }

    #[test]
    fn a_bind_that_cannot_read_or_shape_leaves_nothing_behind() {
        let draw = draw(&words()).unwrap();
        let stored = draw.lookup(&Store::new()).unwrap();
        let mut packed = vec![1, 2];
        let mut scratch = PartWords::default();
        // A guest word that cannot be read is a named refusal, not a value.
        let mut memory = memory();
        memory.bytes.remove(&(SLOT_TABLE + 2));
        let refused = draw.bind(&stored, &mut memory, &mut scratch, &mut packed);
        assert_eq!(refused.err().map(Refused::name), Some("bind_read"));
        assert_eq!((packed.clone(), scratch.stage_count(), scratch.reads.len()), (vec![1, 2], 0, 0));
        // A root pair that is not the root slot's, in a header whose range is not the stage's.
        let mut other = words();
        other.pair.vs.user_end_plus_one = std::num::NonZeroU8::new(9);
        let draw = self::draw(&other).unwrap();
        let refused = draw.bind(&stored, &mut self::memory(), &mut scratch, &mut packed);
        assert_eq!(refused.err().map(Refused::name), Some("program_interface"));
        assert_eq!((packed, scratch.stage_count(), scratch.reads.len()), (vec![1, 2], 0, 0));
    }

    #[test]
    fn the_bind_resolves_nothing_and_the_close_resolves_and_patches_the_info_words() {
        let draw = draw(&words()).unwrap();
        let stored = draw.lookup(&Store::new()).unwrap();
        let mut packed = vec![0xaaaa];
        let mut words = PartWords::default();
        // The bind has no resolver to call: it keeps the words, the reads and the shape.
        let bound = draw.bind(&stored, &mut memory(), &mut words, &mut packed).unwrap();
        assert_eq!(bound.stages[0], Some((1, 1)));
        assert_eq!(bound.stages[1], None);
        assert_eq!(packed.len(), 1 + 31);
        assert_eq!(&packed[1 + 21..1 + 29], &[0; 8], "the info words are the close's");
        assert!(words.reads.len() > 0 && words.stage_count() == 1, "the reads and the values are kept for the close");
        // The close: the index once (bytes), each resource with the store's spec, the info words patched in.
        let mut resolver = Resolver::new();
        let run = draw.resolve(&stored, &bound, &words, &Store::new(), &mut resolver, &mut packed, &mut Vec::new()).unwrap();
        assert_eq!(run.handle, 3);
        assert_eq!(resolver.indexes.len(), 1);
        assert_eq!((resolver.indexes[0].width, resolver.indexes[0].base, resolver.indexes[0].count), (4, INDEX_BASE, 256));
        // The args are the draw's own DRAW_INDEX_OFFSET_2 words 2 and 3 (first index 6, count 30), not the V#'s word 0.
        assert_eq!(resolver.args, vec![IndexArgs { first: 6, count: 30 }]);
        assert_eq!((draw.first_index, draw.index_count), (6, 30));
        assert_eq!(resolver.resolved, 2);
        assert!(resolver.specs.iter().all(|spec| *spec == ResSpec::Buffer { format: 4, dst_sel: 0xfac }));
        assert_eq!(&packed[1 + 21..1 + 25], &[10, 20, 30, 40]);
        assert_eq!(&packed[1 + 25..1 + 29], &[20, 20, 30, 40]);
    }

    #[test]
    fn a_resolver_refusal_keeps_its_own_name_and_the_field_it_stopped_at() {
        let draw = draw(&words()).unwrap();
        let stored = draw.lookup(&Store::new()).unwrap();
        let mut packed = vec![0xaaaa];
        let mut words = PartWords::default();
        let bound = draw.bind(&stored, &mut memory(), &mut words, &mut packed).unwrap();
        let close = |resolver: &mut Resolver| {
            draw.resolve(&stored, &bound, &words, &Store::new(), resolver, &mut packed.clone(), &mut Vec::new())
        };
        let missed = close(&mut Resolver::missing()).err().unwrap();
        assert_eq!((missed.name(), missed.field), ("fixture_resource_miss", "bind.resource"));
        let index = close(&mut Resolver { index_miss: true, ..Resolver::new() }).err().unwrap();
        assert_eq!((index.name(), index.field), ("fixture_index_miss", "bind.index"));
        // An index binding that does not hold the width's range is not a binding: null buffer, misaligned offset, the
        // wrong index type for the width.
        for resolver in [Resolver { index_buffer: 0, ..Resolver::new() }, Resolver { index_offset: 34, ..Resolver::new() },
            Resolver { index_format: Some(vk::IndexType::UINT16), ..Resolver::new() }]
        {
            let mut resolver = resolver;
            let refused = close(&mut resolver).err().unwrap();
            assert_eq!((refused.name(), refused.field), ("slot_binding_unproven", "bind.index"));
            assert_eq!(resolver.resolved, 0, "no resource is asked for after a refused index");
        }
        // The store has no spec for a resource of the stage: a program interface refusal, not a default.
        struct NoSpec(Store);
        impl SlotStore for NoSpec {
            fn resolve(&self, vs: PacketHeader, ps: Option<PacketHeader>) -> Result<SealedPair, Refusal> { self.0.resolve(vs, ps) }
            fn objects(&self, handle: u16) -> Option<PreparedObjects> { self.0.objects(handle) }
            fn lowered(&self, handle: u16) -> Option<Result<&'static Lowered, Refusal>> { self.0.lowered(handle) }
            fn layout(&self, handle: u16) -> Option<&'static [Binding]> { self.0.layout(handle) }
            fn res_spec(&self, _: u16, _: bool, _: u16) -> Option<ResSpec> { None }
            fn limits(&self) -> Option<StoreLimits> { self.0.limits() }
        }
        let refused = draw.resolve(&stored, &bound, &words, &NoSpec(Store::new()), &mut Resolver::new(), &mut packed.clone(), &mut Vec::new());
        assert_eq!(refused.err().map(|r| (r.name(), r.field)), Some(("program_interface", "bind.resource")));
    }

    #[test]
    fn the_index_width_is_the_strides_two_or_four_bytes_and_nothing_else() {
        let words_of = |stride: u32| [INDEX_BASE as u32, (INDEX_BASE >> 32) as u32 | (stride << 16), 256, 0];
        assert_eq!(index_of(words_of(4)).map(|i| (i.base, i.width, i.count)).ok(), Some((INDEX_BASE, 4, 256)));
        assert_eq!(index_of(words_of(2)).map(|i| i.width).ok(), Some(2));
        // Never a default: 0, 1, 3, 8 and the field's top value refuse by name, at the draw's index word.
        for stride in [0, 1, 3, 8, 0x3fff] {
            let refused = index_of(words_of(stride)).err().unwrap();
            assert_eq!((refused.name(), refused.field), ("slot_index_width_unproven", "draw.index"));
        }
        // The lowering takes the refusal; a 2 byte index lowers and is placed as 2 bytes.
        assert_eq!(with(|w| w.index = title(words_of(3))), "slot_index_width_unproven");
        let mut w = words();
        w.index = title(words_of(2));
        let draw = draw(&w).unwrap();
        assert_eq!(draw.index.width, 2);
        let stored = draw.lookup(&Store::new()).unwrap();
        let mut packed = vec![];
        let mut kept = PartWords::default();
        let bound = draw.bind(&stored, &mut memory(), &mut kept, &mut packed).unwrap();
        let mut resolver = Resolver::new();
        draw.resolve(&stored, &bound, &kept, &Store::new(), &mut resolver, &mut packed, &mut Vec::new()).unwrap();
        assert_eq!(resolver.indexes[0].width, 2);
    }

    /// Two draws bound into one block, each with its own kept words (the close's input).
    struct Pass {
        draws: Vec<SlotDraw>,
        bound: Vec<SlotBound>,
        words: Vec<PartWords>,
        packed: Vec<u32>,
        memory: Memory,
    }

    fn pass_of_two() -> Pass {
        let mut second_words = words();
        second_words.draw_range = title([36, 12]);
        let draws = vec![draw(&words()).unwrap(), draw(&second_words).unwrap()];
        let stored = draws[0].lookup(&Store::new()).unwrap();
        let (mut bound, mut kept, mut packed, mut memory) = (Vec::new(), Vec::new(), Vec::new(), memory());
        for draw in &draws {
            let mut words = PartWords::default();
            bound.push(draw.bind(&stored, &mut memory, &mut words, &mut packed).unwrap());
            kept.push(words);
        }
        Pass { draws, bound, words: kept, packed, memory }
    }

    fn close(pass: &mut Pass, store: &Store, resolver: &mut Resolver, settle: &mut Settle) -> Check<(Vec<SlotRun>, Vec<Tsharp>)> {
        close_written(pass, store, resolver, settle, Ok(&[]))
    }

    fn close_written(
        pass: &mut Pass, store: &Store, resolver: &mut Resolver, settle: &mut Settle, written: Result<&[(u64, u64)], &'static str>,
    ) -> Check<(Vec<SlotRun>, Vec<Tsharp>)> {
        let items: Vec<CloseDraw<'_>> = pass.draws.iter().zip(&pass.bound).zip(&pass.words)
            .map(|((draw, bound), words)| CloseDraw { draw, bound, words, handle: 3 }).collect();
        // (Each draw's pair is the store's `SealedPair { handle: 3, .. }`, as the close found it.)
        close_draws(&items, store, resolver, settle, &mut pass.memory, &mut pass.packed, written).map(|(runs, sampled, pairs)| {
            assert_eq!(pairs.len(), runs.len());
            assert!(pairs.iter().all(|pair| pair.handle == 3));
            (runs, sampled)
        })
    }

    #[test]
    fn the_bind_keeps_each_draws_words_and_the_close_settles_them_before_anything_resolves() {
        // Each draw kept its own words: the root slot table and the recipe's reads, one log per draw.
        let mut pass = pass_of_two();
        assert!(pass.words.iter().all(|w| w.reads.len() == 9 && w.stage_count() == 1));
        // Settled and unchanged: both draws are resolved, in order, once each.
        let mut resolver = Resolver::new();
        let mut settle = Settle { answer: Settled::Proven, calls: 0 };
        let (runs, sampled) = close(&mut pass, &Store::new(), &mut resolver, &mut settle).unwrap();
        assert_eq!((runs.len(), sampled.len(), settle.calls, resolver.indexes.len(), resolver.resolved), (2, 0, 2, 2, 4));
        // An answer that is not Proven (the source's own cause is not a name here) refuses before the resolver is asked.
        let mut pass = pass_of_two();
        let mut resolver = Resolver::new();
        let mut settle = Settle { answer: Settled::Unknown("gpu_write_pending"), calls: 0 };
        let refused = close(&mut pass, &Store::new(), &mut resolver, &mut settle).err().unwrap();
        assert_eq!((refused.name(), refused.field), ("slot_words_unsettled", "bind.words"));
        assert_eq!((settle.calls, resolver.indexes.len(), resolver.resolved), (1, 0, 0));
        // A byte that changed between the bind and the close (the interval's own write): refused by the re-read, and the
        // second draw's words are not enough to save the first.
        let mut pass = pass_of_two();
        pass.memory.put16(SLOT_TABLE + 2, 7);
        let mut resolver = Resolver::new();
        let mut settle = Settle { answer: Settled::Proven, calls: 0 };
        let refused = close(&mut pass, &Store::new(), &mut resolver, &mut settle).err().unwrap();
        assert_eq!(refused.name(), "slot_words_unsettled");
        assert_eq!((resolver.indexes.len(), resolver.resolved), (0, 0));
        // A guest range that cannot be read again is not settled either.
        let mut pass = pass_of_two();
        pass.memory.bytes.remove(&(SLOT_TABLE + 2));
        let refused = close(&mut pass, &Store::new(), &mut Resolver::new(), &mut Settle { answer: Settled::Proven, calls: 0 });
        assert_eq!(refused.err().map(Refused::name), Some("slot_words_unsettled"));
        // The second draw's change refuses the pass before the first draw is resolved.
        let mut pass = pass_of_two();
        let at = pass.words[1].reads.ranges().last().unwrap().0;
        let byte = pass.memory.bytes[&at];
        pass.memory.bytes.insert(at, !byte);
        let mut resolver = Resolver::new();
        let refused = close(&mut pass, &Store::new(), &mut resolver, &mut Settle { answer: Settled::Proven, calls: 0 });
        assert_eq!(refused.err().map(Refused::name), Some("slot_words_unsettled"));
        assert_eq!(resolver.indexes.len(), 0, "every draw is settled before the first is resolved");
        // A draw that read nothing has nothing to settle (the source is never asked: its assert would fire).
        let mut empty = PartWords::default();
        let none: Result<&[(u64, u64)], &'static str> = Err("slot_write_set_unproven");
        assert_eq!(settle_words(&empty, &mut Memory::default(), &mut Settle { answer: Settled::Unknown("x"), calls: 0 }, none), Ok(()));
        empty.clear();
    }

    #[test]
    fn a_kept_read_inside_the_passes_write_set_is_refused_before_anything_is_settled_or_resolved() {
        let first = |pass: &Pass| pass.words[0].reads.ranges().next().map(|(at, bytes)| (at, bytes.len() as u64)).unwrap();
        // A write set that overlaps a read of the second draw refuses, and the source is never asked.
        let mut pass = pass_of_two();
        let (at, len) = pass.words[1].reads.ranges().last().map(|(at, bytes)| (at, bytes.len() as u64)).unwrap();
        let mut resolver = Resolver::new();
        let mut settle = Settle { answer: Settled::Proven, calls: 0 };
        let overlapping = [(at + len - 1, 64)];
        let refused = close_written(&mut pass, &Store::new(), &mut resolver, &mut settle, Ok(&overlapping)).err().unwrap();
        assert_eq!((refused.name(), refused.field), ("slot_words_pass_written", "bind.words"));
        assert_eq!((resolver.indexes.len(), resolver.resolved), (0, 0), "no draw is resolved");
        assert!(settle.calls <= 1, "a draw refused for its overlap is never settled");
        // A write set that contains a whole read refuses too, and one that lies inside it.
        let mut pass = pass_of_two();
        let (at, len) = first(&pass);
        for range in [(at.saturating_sub(8), len + 16), (at + 1, 1)] {
            let refused = close_written(&mut pass, &Store::new(), &mut Resolver::new(), &mut Settle { answer: Settled::Proven, calls: 0 }, Ok(&[range]));
            assert_eq!(refused.err().map(Refused::name), Some("slot_words_pass_written"), "{range:x?}");
        }
        // No overlap: touching ranges, a far range and an empty one pass (the bytes are still settled as before).
        let mut pass = pass_of_two();
        let (at, len) = first(&pass);
        let clear = [(at - 16, 16), (at + len + 0x10_0000, 0x1000), (at, 0)];
        let mut settle = Settle { answer: Settled::Proven, calls: 0 };
        let done = close_written(&mut pass, &Store::new(), &mut Resolver::new(), &mut settle, Ok(&clear));
        assert_eq!(done.map(|(runs, _)| runs.len()), Ok(2));
        assert_eq!(settle.calls, 2);
        // The write set is not proven: nothing is compared, so nothing is proven.
        let mut pass = pass_of_two();
        let mut resolver = Resolver::new();
        let mut settle = Settle { answer: Settled::Proven, calls: 0 };
        let refused = close_written(&mut pass, &Store::new(), &mut resolver, &mut settle, Err("slot_write_set_unproven")).err().unwrap();
        assert_eq!((refused.name(), refused.field), ("slot_write_set_unproven", "bind.words"));
        assert_eq!((settle.calls, resolver.resolved), (0, 0));
    }

    #[test]
    fn a_pair_that_is_not_the_one_the_draw_was_lowered_under_is_refused_at_the_close() {
        let mut pass = pass_of_two();
        let items: Vec<CloseDraw<'_>> = pass.draws.iter().zip(&pass.bound).zip(&pass.words)
            .map(|((draw, bound), words)| CloseDraw { draw, bound, words, handle: 9 }).collect();
        // The close's resolve of the stage headers gives handle 3, the bind's lookup gave 9: nothing is resolved or pushed
        // (the capture has no pair id: the headers' resolution is the only key, compared by handle).
        let mut resolver = Resolver::new();
        let refused = close_draws(&items, &Store::new(), &mut resolver, &mut Settle { answer: Settled::Proven, calls: 0 },
            &mut pass.memory, &mut pass.packed, Ok(&[]));
        assert_eq!(refused.err().map(|r| (r.name(), r.field)), Some(("slot_pair_differs", "pair")));
        assert_eq!(resolver.resolved, 0, "no run was made");
        // The handle the bind used (3) is the one the close finds: nothing changes.
        let items: Vec<CloseDraw<'_>> = pass.draws.iter().zip(&pass.bound).zip(&pass.words)
            .map(|((draw, bound), words)| CloseDraw { draw, bound, words, handle: 3 }).collect();
        let same = close_draws(&items, &Store::new(), &mut Resolver::new(), &mut Settle { answer: Settled::Proven, calls: 0 },
            &mut pass.memory, &mut pass.packed, Ok(&[]));
        assert_eq!(same.map(|(runs, _, _)| runs.len()).ok(), Some(2));
    }

    #[test]
    fn a_handle_with_no_objects_at_the_close_is_unstored_and_pushes_no_run() {
        let mut pass = pass_of_two();
        let items: Vec<CloseDraw<'_>> = pass.draws.iter().zip(&pass.bound).zip(&pass.words)
            .map(|((draw, bound), words)| CloseDraw { draw, bound, words, handle: 3 }).collect();
        let mut resolver = Resolver::new();
        let refused = close_draws(&items, &Store { unstored: true, ..Store::new() }, &mut resolver,
            &mut Settle { answer: Settled::Proven, calls: 0 }, &mut pass.memory, &mut pass.packed, Ok(&[]));
        assert_eq!(refused.err().map(|r| (r.name(), r.field)), Some(("slot_pair_unstored", "pair")));
        assert_eq!(resolver.resolved, 0, "no run was made");
    }

    #[test]
    fn off_is_zero_work_and_zero_reads() {
        // Every field of the words and of the pass is unread. An armed lowering names the first; off never looks.
        let mut w = words();
        w.technique = unread("draw.technique");
        w.index = unread("draw.index");
        let mut p = pass();
        p.forms.slot0 = unread("forms.slot0");
        p.extent = unread("pass.extent");
        assert_eq!(refusal(p.check_armed(false)), "slot_off");
        assert_eq!(refusal(p.check_armed(true)), "slot_state_unread");
        assert_eq!(refusal(SlotDraw::from_words_armed(false, &checked(), &w)), "slot_off");
        assert_eq!(refusal(SlotDraw::from_words_armed(true, &checked(), &w)), "slot_state_unread");
        assert_eq!(SlotRefusal::OWN.iter().filter(|r| r.name() == "slot_off").count(), 1);
        if !armed() {
            assert_eq!(refusal(pass().check()), "slot_off");
            assert_eq!(refusal(SlotDraw::from_words(&checked(), &words())), "slot_off");
        }
    }

    #[test]
    fn every_named_refusal_is_distinct_and_the_requested_names_exist() {
        let mut names: Vec<&str> = SlotRefusal::OWN.iter().map(|r| r.name()).collect();
        for wanted in ["slot_pair_unstored", "slot_state_unread", "slot_binding_unproven", "slot_colour_write",
            "slot_stencil_unproven", "fade_walk_unsupported", "optional_drawer_unsupported", "indirect_multi_unsupported",
            "slot0_unsupported", "slot_index_width_unproven", "slot_words_unsettled"]
        {
            assert!(names.contains(&wanted), "{wanted}");
        }
        names.sort_unstable();
        let count = names.len();
        names.dedup();
        assert_eq!(names.len(), count);
        assert_eq!(SlotRefusal::State(Refusal::StoreMiss).name(), "store_miss");
        assert_eq!(SlotRefusal::Resolver("rres_view_busy").name(), "rres_view_busy");
    }

    fn direct_device(device: &ash::Device) -> Device {
        unsafe extern "system" fn no_proc(_: vk::Device, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction { None }
        let proc: vk::PFN_vkGetDeviceProcAddr = no_proc;
        let instance = unsafe {
            ash::Instance::load_with(
                |name| if name == c"vkGetDeviceProcAddr" { proc as *const std::ffi::c_void } else { std::ptr::null() },
                vk::Instance::null(),
            )
        };
        Device { shaders: ext::shader_object::Device::new(&instance, device), capabilities: CAPS, cache: Default::default(), store: None }
    }

    #[test]
    fn append_binds_once_per_run_then_adds_one_draw_op() {
        let device = defer::test_device();
        let direct = direct_device(&device);
        let first = draw(&words()).unwrap();
        let mut second_words = words();
        second_words.draw_range = title([36, 12]);
        let second = draw(&second_words).unwrap();
        let (run, _, _) = bound(&first);
        let mut recorder = PartRecorder::new(CAPS);
        recorder.start(Uploaded { sgpr: vk::Buffer::from_raw(3), sgpr_base: 128, sgpr_range: 65536, ..Uploaded::default() });
        run.unwrap().push(&mut recorder);
        defer::claim([0x7301, 0x7302].map(vk::CommandBuffer::from_raw));
        let cb = vk::CommandBuffer::from_raw(0x7301);
        let mut price = C2Price::new(false);
        let moved = |draw: &SlotDraw, recorder: &mut PartRecorder, price: &mut C2Price| {
            let before = defer::native_snapshot().unwrap();
            assert!(unsafe { append_armed(true, recorder, cb, &device, &direct, 0, draw, price) });
            let after = defer::native_snapshot().unwrap();
            (after.words_len - before.words_len, after.ops_len - before.ops_len)
        };
        let opener = moved(&first, &mut recorder, &mut price);
        assert!(opener.0 > 0 && opener.1 > 1, "{opener:?}");
        // Same run: no words, one op, and the draw is the draw's own.
        assert_eq!(moved(&second, &mut recorder, &mut price), (0, 1));
        // Off records nothing; a run the recorder does not have records nothing.
        let before = defer::native_snapshot().unwrap();
        assert!(!unsafe { append_armed(false, &mut recorder, cb, &device, &direct, 0, &second, &mut price) });
        assert!(!unsafe { append_armed(true, &mut recorder, cb, &device, &direct, 1, &second, &mut price) });
        assert_eq!(defer::native_snapshot().unwrap(), before);
        let _ = defer::release();
    }

    // -----------------------------------------------------------------------------------------
    // The pass epoch

    use super::super::native_order::{NativeOrder, OrderView};
    use crate::gpu::native_frame::compute::GuestRange;
    use crate::gpu::native_frame::issue::seam::RangeMark;
    use crate::gpu::native_frame::submit::MAX_QUEUES;
    use std::cell::{Cell, RefCell};

    /// A native engine's range history with a clock: each event carries the sequence number the next mark is taken at.
    #[derive(Default)]
    struct Clock {
        slot: usize,
        seq: Cell<u64>,
        events: RefCell<Vec<(u64, u64, u64)>>,
        /// (lo, hi, queue, batch) pending native writes.
        writers: Vec<(u64, u64, usize, u64)>,
        done: [u64; MAX_QUEUES],
    }

    impl Clock {
        fn touch(&self, lo: u64, hi: u64) {
            self.seq.set(self.seq.get() + 1);
            self.events.borrow_mut().push((self.seq.get(), lo, hi));
        }
    }

    impl OrderView for Clock {
        fn slot(&self) -> usize { self.slot }

        fn mark(&self) -> Option<RangeMark> { Some(RangeMark { touched: self.seq.get(), image: 0, cp: 0, map: 1, copies: 0 }) }

        fn unchanged(&self, r: GuestRange, since: RangeMark) -> Option<bool> {
            Some(!self.events.borrow().iter().any(|&(seq, lo, hi)| seq > since.touched && lo < r.base + r.len && r.base < hi))
        }

        fn writers(&self, r: GuestRange) -> Vec<(usize, u64)> {
            self.writers.iter().filter(|w| w.0 < r.base + r.len && r.base < w.1).map(|w| (w.2, w.3)).collect()
        }

        fn done(&self, slot: usize) -> u64 { self.done[slot] }

        fn effect_pending(&self, _: GuestRange, _: &[u8]) -> bool { false }

        fn book(&self, _: GuestRange) -> Option<&'static str> { None }
    }

    /// A source that answers as scripted and counts its epochs and the size of each log it was asked about.
    struct Scripted {
        answer: Settled,
        epochs: u64,
        asked: Vec<usize>,
    }

    impl Scripted {
        fn new(answer: Settled) -> Self { Self { answer, epochs: 0, asked: Vec::new() } }
    }

    impl SettleSource for Scripted {
        fn settle_epoch(&mut self) -> SettleEpoch {
            self.epochs += 1;
            SettleEpoch::new(self.epochs)
        }

        fn settled(&mut self, log: &ReadLog, span: SpanKind, epoch: &SettleEpoch) -> Settled {
            assert_eq!(span, SpanKind::Point);
            assert_eq!(*epoch, SettleEpoch::new(self.epochs), "the epoch handed out last");
            self.asked.push(log.len());
            self.answer
        }
    }

    /// Two draws bound with `bind_ordered` under an epoch the source gave first; `between` runs after the epoch and
    /// before the first bind read (another queue's write landing in that window).
    fn ordered_pass(source: &mut dyn SettleSource, between: impl FnOnce()) -> (Pass, SlotEpoch) {
        let mut epoch = SlotEpoch::open_armed(true, source).unwrap();
        between();
        let mut second_words = words();
        second_words.draw_range = title([36, 12]);
        let draws = vec![draw(&words()).unwrap(), draw(&second_words).unwrap()];
        let stored = draws[0].lookup(&Store::new()).unwrap();
        let (mut bound, mut kept, mut packed, mut memory) = (Vec::new(), Vec::new(), Vec::new(), memory());
        for draw in &draws {
            let mut words = PartWords::default();
            bound.push(draw.bind_ordered(&stored, &mut memory, &mut words, &mut packed, &mut epoch).unwrap());
            kept.push(words);
        }
        assert_eq!(epoch.binds(), 2);
        (Pass { draws, bound, words: kept, packed, memory }, epoch)
    }

    /// The close of the first `count` draws: (runs, pairs).
    fn close_ordered(
        pass: &mut Pass, count: usize, epoch: SlotEpoch, resolver: &mut Resolver, source: &mut dyn SettleSource,
        written: Result<&[(u64, u64)], &'static str>,
    ) -> Check<(usize, usize)> {
        let items: Vec<CloseDraw<'_>> = pass.draws.iter().zip(&pass.bound).zip(&pass.words).take(count)
            .map(|((draw, bound), words)| CloseDraw { draw, bound, words, handle: 3 }).collect();
        close_draws_ordered(&items, &Store::new(), resolver, source, &mut pass.memory, &mut pass.packed, written, epoch)
            .map(|(runs, _, pairs)| (runs.len(), pairs.len()))
    }

    fn name_and_field(result: Check<(usize, usize)>) -> (&'static str, &'static str) {
        let refused = result.err().expect("the close was not refused");
        (refused.name(), refused.field)
    }

    #[test]
    fn an_event_after_the_epoch_and_before_the_first_read_refuses_and_one_before_it_does_not() {
        let table = (SLOT_TABLE, SLOT_TABLE + 8);
        // Another queue writes the root slot table after the epoch, before the bind's first read: the history sees it
        // after the mark, whatever the bind read afterwards.
        let clock = Clock::default();
        let mut order = NativeOrder::new(&clock);
        let (mut pass, epoch) = ordered_pass(&mut order, || clock.touch(table.0, table.1));
        let mut resolver = Resolver::new();
        let refused = close_ordered(&mut pass, 2, epoch, &mut resolver, &mut order, Ok(&[]));
        assert_eq!(name_and_field(refused), ("slot_words_unsettled", "order_range_moved"));
        assert_eq!((resolver.indexes.len(), resolver.resolved), (0, 0), "no draw is resolved");
        // The same write before the epoch is in the bytes the bind read: the source proves, and both draws resolve.
        let clock = Clock::default();
        clock.touch(table.0, table.1);
        let mut order = NativeOrder::new(&clock);
        let (mut pass, epoch) = ordered_pass(&mut order, || {});
        let mut resolver = Resolver::new();
        let done = close_ordered(&mut pass, 2, epoch, &mut resolver, &mut order, Ok(&[]));
        assert_eq!(done, Ok((2, 2)));
        assert_eq!((resolver.indexes.len(), resolver.resolved), (2, 4));
        // A write elsewhere, after the epoch, is not these draws' business.
        let clock = Clock::default();
        let mut order = NativeOrder::new(&clock);
        let (mut pass, epoch) = ordered_pass(&mut order, || clock.touch(0x9000, 0x9100));
        let done = close_ordered(&mut pass, 2, epoch, &mut Resolver::new(), &mut order, Ok(&[]));
        assert_eq!(done, Ok((2, 2)));
    }

    #[test]
    fn a_pending_writer_is_a_refusal_never_a_wait_on_any_queue_including_the_readers_own() {
        let queued = |slot: usize, value: u64| {
            let mut done = [0u64; MAX_QUEUES];
            done[slot] = value;
            Clock { slot: 0, writers: vec![(USER_DATA, USER_DATA + 8, slot, 5)], done, ..Clock::default() }
        };
        for (slot, cause) in [(0, "order_own_queue_pending"), (3, "order_writer_pending")] {
            let clock = queued(slot, 4);
            let mut order = NativeOrder::new(&clock);
            let (mut pass, epoch) = ordered_pass(&mut order, || {});
            let mut resolver = Resolver::new();
            let refused = close_ordered(&mut pass, 2, epoch, &mut resolver, &mut order, Ok(&[]));
            assert_eq!(name_and_field(refused), ("slot_words_unsettled", cause));
            assert_eq!(resolver.resolved, 0);
            // The batch done on its queue's completed timeline: the same pass settles.
            let clock = queued(slot, 5);
            let mut order = NativeOrder::new(&clock);
            let (mut pass, epoch) = ordered_pass(&mut order, || {});
            assert_eq!(close_ordered(&mut pass, 2, epoch, &mut Resolver::new(), &mut order, Ok(&[])), Ok((2, 2)));
        }
    }

    #[test]
    fn the_close_asks_the_source_once_for_every_draws_reads_and_names_its_cause() {
        let mut source = Scripted::new(Settled::Proven);
        let (mut pass, epoch) = ordered_pass(&mut source, || {});
        assert_eq!(source.epochs, 1, "one epoch for the pass, before its draws bound");
        let mut resolver = Resolver::new();
        assert_eq!(close_ordered(&mut pass, 2, epoch, &mut resolver, &mut source, Ok(&[])), Ok((2, 2)));
        assert_eq!((source.asked.clone(), resolver.resolved), (vec![18], 4), "both draws' nine reads in one answer");
        // The source's cause is the refusal's field, and nothing resolves.
        let mut source = Scripted::new(Settled::Unknown("gpu_write_pending"));
        let (mut pass, epoch) = ordered_pass(&mut source, || {});
        let mut resolver = Resolver::new();
        let refused = close_ordered(&mut pass, 2, epoch, &mut resolver, &mut source, Ok(&[]));
        assert_eq!(name_and_field(refused), ("slot_words_unsettled", "gpu_write_pending"));
        assert_eq!((source.asked.len(), resolver.indexes.len(), resolver.resolved), (1, 0, 0));
    }

    #[test]
    fn draws_bound_under_another_epoch_or_none_or_not_all_of_them_are_not_settled() {
        let mut source = Scripted::new(Settled::Proven);
        // The epoch of another pass: both draws counted, no stamp matches.
        let (mut pass, _) = ordered_pass(&mut source, || {});
        let (_, other) = ordered_pass(&mut source, || {});
        let refused = close_ordered(&mut pass, 2, other, &mut Resolver::new(), &mut source, Ok(&[]));
        assert_eq!(name_and_field(refused), ("slot_words_unsettled", "bind.epoch"));
        // Draws bound without an epoch (`bind`): none are stamped, and an epoch opened after them counts none.
        let mut unstamped = pass_of_two();
        let late = SlotEpoch::open_armed(true, &mut source).unwrap();
        let refused = close_ordered(&mut unstamped, 2, late, &mut Resolver::new(), &mut source, Ok(&[]));
        assert_eq!(name_and_field(refused), ("slot_words_unsettled", "bind.epoch"));
        // A close that leaves a bound draw out (or adds one) differs from the epoch's count.
        let (mut pass, epoch) = ordered_pass(&mut source, || {});
        let mut resolver = Resolver::new();
        let refused = close_ordered(&mut pass, 1, epoch, &mut resolver, &mut source, Ok(&[]));
        assert_eq!(name_and_field(refused), ("slot_words_unsettled", "bind.epoch"));
        assert_eq!(resolver.resolved, 0);
        assert!(source.asked.is_empty(), "the source is not asked about draws that are not the epoch's");
        // The matching count and stamps settle.
        let (mut pass, epoch) = ordered_pass(&mut source, || {});
        assert_eq!(close_ordered(&mut pass, 2, epoch, &mut Resolver::new(), &mut source, Ok(&[])), Ok((2, 2)));
    }

    #[test]
    fn an_epoch_only_answers_for_the_source_that_gave_it() {
        let clock = Clock::default();
        let mut first = NativeOrder::new(&clock);
        let (mut pass, epoch) = ordered_pass(&mut first, || {});
        // Another source (no open epoch) cannot prove what the first one's mark covers.
        let mut second = NativeOrder::new(&clock);
        let refused = close_ordered(&mut pass, 2, epoch, &mut Resolver::new(), &mut second, Ok(&[]));
        assert_eq!(name_and_field(refused), ("slot_words_unsettled", "order_epoch_stale"));
    }

    #[test]
    fn the_ordered_close_keeps_the_write_set_and_reread_checks_and_off_takes_no_epoch() {
        // A changed byte after a proven answer: the reread refuses.
        let mut source = Scripted::new(Settled::Proven);
        let (mut pass, epoch) = ordered_pass(&mut source, || {});
        pass.memory.put16(SLOT_TABLE + 2, 7);
        let mut resolver = Resolver::new();
        let refused = close_ordered(&mut pass, 2, epoch, &mut resolver, &mut source, Ok(&[]));
        assert_eq!(name_and_field(refused), ("slot_words_unsettled", "bind.words"));
        assert_eq!((source.asked.len(), resolver.resolved), (1, 0));
        // A kept read in the pass's write set, and a write set that is not proven: refused before the source is asked.
        let mut source = Scripted::new(Settled::Proven);
        let (mut pass, epoch) = ordered_pass(&mut source, || {});
        let refused = close_ordered(&mut pass, 2, epoch, &mut Resolver::new(), &mut source, Ok(&[(SLOT_TABLE, 64)]));
        assert_eq!(name_and_field(refused), ("slot_words_pass_written", "bind.words"));
        let (mut pass, epoch) = ordered_pass(&mut source, || {});
        let refused = close_ordered(&mut pass, 2, epoch, &mut Resolver::new(), &mut source, Err("slot_write_set_unproven"));
        assert_eq!(name_and_field(refused), ("slot_write_set_unproven", "bind.words"));
        assert!(source.asked.is_empty());
        // Off: no epoch is taken from the source.
        let mut source = Scripted::new(Settled::Proven);
        assert_eq!(SlotEpoch::open_armed(false, &mut source).err().map(Refused::name), Some("slot_off"));
        assert_eq!(source.epochs, 0);
    }
}
