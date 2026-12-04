//! C2's recorder-local preflight and issue contract. The caller owns the old
//! rendering claim, and its batch retains all issued handles and SGPR storage.

use std::ops::Range;

use ash::vk;

use super::{counts::{C2Phase, C2Price}, record::{COLOR_SLOTS, DrawWords, Family}};
use crate::gpu::vk::defer::{self, RoomError, RoomSnap};

pub(in crate::gpu::native_pass) use super::draw::Draw;

macro_rules! refusals {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        #[repr(usize)]
        pub(in crate::gpu) enum Refusal { $($variant),+ }
        impl Refusal {
            pub(in crate::gpu::native_pass) const ALL: &[Self] = &[$(Self::$variant),+];
            pub(in crate::gpu::native_pass) const fn name(self) -> &'static str {
                match self { $(Self::$variant => $name),+ }
            }
        }
    };
}

refusals! {
    MainCp => "main_cp_part", Small => "part_small", BatchBegin => "batch_begin", LateHook => "late_hook",
    Target => "target_differs", TargetSampled => "target_sampled", ClearPending => "clear_pending",
    ClearSubstitution => "clear_substitution", IndexBounds => "index_bounds", IndexCpWrite => "index_cp_write",
    Unheld => "unheld", Capacity => "defer_capacity", BindOverlay => "bind_overlay", BindUnknown => "bind_unknown",
    BindUnwitnessed => "bind_unwitnessed", BindRead => "bind_read", StoreMiss => "store_miss",
    HeaderChanged => "store_header_changed", PairWaysFull => "pair_ways_full", ForeignShader => "foreign_shader",
    ProgramInterface => "program_interface", StageWrites => "c2:stage_writes",
    NoPlanBit => "resolver_buffer_snapshot_needed:no_plan_bit", Root => "root_guard_disagrees",
    DepthClip => "depth_clip_witness_differs", Viewport => "viewport_witness_differs",
    BiasClamp => "bias_clamp_witness_differs", ShaderControl => "shader_control_witness_differs",
    ClipUnavailable => "depth_clip", ViewportUnavailable => "viewport_uncompared",
    PresetUnavailable => "depth_control_uncompared", StoreUnformed => "store_unformed",
    RenderingUnavailable => "rendering_claim_unavailable", MemberUnsettled => "settled_different",
    PartMoved => "part_moved", NoDsEffect => "no_ds_effect", DsWritesDiffer => "ds_writes_differ",
    StencilExportWords => "stencil_export_words",
    DeferRoomShort => "defer_room_short", RoomUnknownP3 => "room_unknown_p3", RoomBatchChanged => "room_batch_changed",
    RoomCbChanged => "room_cb_changed", RoomRenderingChanged => "room_rendering_changed",
    RoomHandlesChanged => "room_handles_changed", RoomGrew => "room_grew",
    ShActionUnknown => "sh_action_unknown", ShActionDiffers => "sh_action_differs", PartExtended => "part_extended",
    SpanUnwatched => "span_unwatched", SpanStateUnread => "span_state_unread", SpanStateUnowned => "span_state_unowned",
    SpanStateDiffers => "span_state_differs", SpanTargetChanged => "span_target_changed", SpanPairsUnproven => "span_pairs_unproven",
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct Tag {
    pub slot: usize,
    pub serial: u64,
    pub recording: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum RuntimeRoute { Old, GiveBack, ClaimLost, Issued }

/// Only drawn sources belong in this type. Live guards can return a refusal,
/// but have no variant from which to construct a drawn value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Source {
    SettledWords, RunIndex, TitleTopology, Preset, RasterConstructor, PolygonConstructor,
    Defaults, ViewportEmission, ClipImmediate, ShaderObjectHeader, A7Program, RootSelection,
    ApprovedCopy, RetainedImage,
}

const DRAWN: &[(&str, Source)] = &[
    ("draw_words", Source::SettledWords), ("index", Source::RunIndex), ("topology", Source::TitleTopology),
    ("depth_stencil", Source::Preset), ("raster_and_bias", Source::RasterConstructor),
    ("polygon", Source::PolygonConstructor), ("fixed_state", Source::Defaults),
    ("viewport_and_scissor", Source::ViewportEmission), ("depth_clip", Source::ClipImmediate),
    ("shader_header", Source::ShaderObjectHeader), ("objects_layout_and_plan", Source::A7Program),
    ("root_and_selection", Source::RootSelection), ("slot_and_stream_bytes", Source::ApprovedCopy),
    ("attachment", Source::RetainedImage),
];

const _: () = {
    let mut i = 0;
    while i < DRAWN.len() {
        assert!(!DRAWN[i].0.is_empty());
        i += 1;
    }
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Identity {
    pub batch: u64,
    pub command_buffer: u64,
    pub rendering: u64,
    pub target: u64,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct ClearState {
    pub substitutes_draw: bool,
    /// Pending on any used depth/stencil attachment, including layered views.
    pub pending: bool,
}

impl ClearState {
    pub(super) fn check(self) -> Result<(), Refusal> {
        if self.substitutes_draw { return Err(Refusal::ClearSubstitution); }
        if self.pending { return Err(Refusal::ClearPending); }
        Ok(())
    }
}

pub(in crate::gpu::native_pass) enum Preflight<R> {
    Prepared(Prepared<R>),
    Refused(Refusal),
    GiveBack,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum Stopped { Refused(Refusal), GiveBack }

/// Successful preparation carries the owner's reservation. Its drop releases
/// the unused portion only. The owner retains the issued prefix in the batch.
pub(in crate::gpu::native_pass) struct Prepared<R> {
    tag: Tag,
    family: Family,
    members: Range<usize>,
    last: Option<usize>,
    /// Set by a failed recheck: this member and every later one stay old.
    closed: Option<Refusal>,
    reported: bool,
    reservation: R,
}

pub(in crate::gpu::native_pass) fn preflight<R>(
    tag: Tag, family: Family, members: Range<usize>, identity: Identity, clear: ClearState, price: &mut C2Price,
    prepare: impl FnOnce(&mut C2Price) -> Result<(Identity, Option<R>), Stopped>,
) -> Preflight<R> {
    price.phase(C2Phase::Preflight, |price| {
        if members.is_empty() { return Preflight::Refused(Refusal::PartMoved); }
        if let Err(reason) = clear.check() { return Preflight::Refused(reason); }
        match prepare(price) {
            Err(Stopped::Refused(reason)) => Preflight::Refused(reason),
            Err(Stopped::GiveBack) => Preflight::GiveBack,
            Ok((after, _)) if after != identity => Preflight::Refused(Refusal::Target),
            Ok((_, None)) => Preflight::Refused(Refusal::Capacity),
            Ok((_, Some(reservation))) => {
                price.prepared();
                Preflight::Prepared(Prepared { tag, family, members, last: None, closed: None, reported: false, reservation })
            }
        }
    })
}

/// A reservation that learns when a member of its part has been issued.
pub(in crate::gpu::native_pass) trait Held {
    fn issued(&mut self);
}

impl Held for () {
    fn issued(&mut self) {}
}

impl<R: Held> Prepared<R> {
    /// C3 supplies the member claim. A failed claim has no emission. Expand
    /// the five settled words only on the successful side of the claim.
    /// `recheck` holds the reservation at this member, before its claim. A
    /// refusal leaves the member unclaimed, latches the part closed, and this
    /// member and every later one go old before any claim.
    pub(in crate::gpu::native_pass) fn issue(
        &mut self, tag: Tag, member: usize, words: DrawWords, price: &mut C2Price,
        recheck: impl FnOnce(&R) -> Result<(), Refusal>, claim: impl FnOnce() -> bool,
        emit: impl FnOnce(&mut R, super::draw::Draw, &mut C2Price),
    ) -> RuntimeRoute {
        if tag != self.tag { return RuntimeRoute::Old; }
        if !self.members.contains(&member) {
            // A member past the part's end, after the recorder was extended: the part closes by
            // name, once, and the member is old.
            if member >= self.members.end && self.closed.is_none() { self.closed = Some(Refusal::PartExtended); }
            return RuntimeRoute::Old;
        }
        if let Some(last) = self.last {
            if member == last { return RuntimeRoute::ClaimLost; }
            // An earlier ordinal may have been skipped. Return it to the
            // recording owner for its prior-claim check before any old entry.
            if member < last { return RuntimeRoute::GiveBack; }
        }
        if self.closed.is_some() { return RuntimeRoute::Old; }
        price.phase(C2Phase::Issue, |price| {
            if let Err(reason) = recheck(&self.reservation) {
                self.closed = Some(reason);
                return RuntimeRoute::Old;
            }
            if !claim() { return RuntimeRoute::ClaimLost; }
            let first_member = self.last.is_none();
            self.last = Some(member);
            let (count, instances, first, vertex, instance) = words.expanded();
            emit(&mut self.reservation, super::draw::Draw::Expanded(count, instances, first, vertex, instance), price);
            self.reservation.issued();
            price.emitted(first_member, self.family);
            RuntimeRoute::Issued
        })
    }

    /// The reason the part closed early, once. The owner counts it and closes
    /// the issued prefix once.
    pub(in crate::gpu::native_pass) fn early_close(&mut self) -> Option<Refusal> {
        if self.reported { return None; }
        self.reported = self.closed.is_some();
        self.closed
    }
}

// ---------------------------------------------------------------------------------------------
// P7: the old indirect DRAW arm's SH decision, written once for both paths. The old arm (cp.rs)
// reads these inputs live and in order; the native preflight reads a snapshot of them and the
// sealed walk's own words, and must reach the same answer without touching the CP.

/// How the old DRAW_INDEX_INDIRECT arm hands the base vertex and start instance to the shader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum DrawShPath { Card, Cpu, BaseInstance { fallback: bool } }

/// The first user-data SH register of the geometry stage.
pub(in crate::gpu) const GS_USER_DATA: u32 = 0x8C;

/// What `path` leaves in the CP's SH registers, as `[vertex, instance]` (register, value). The
/// packet's location word `encoded` is BASE_VTX_LOC [15:0] and START_INST_LOC [31:16].
pub(in crate::gpu) fn sh_writes(
    path: DrawShPath, encoded: u32, instance_fallback: u32, words: [u32; 5],
) -> [Option<(u32, u32)>; 2] {
    let vertex = encoded & 0xffff;
    let instance = match encoded >> 16 { 0 => instance_fallback, location => location };
    let vertex = (vertex != 0).then_some((vertex, words[3]));
    let instance = (instance != 0).then_some((instance, words[4]));
    match path {
        DrawShPath::Card | DrawShPath::BaseInstance { fallback: false } => [None, None],
        DrawShPath::Cpu => [vertex, instance],
        DrawShPath::BaseInstance { fallback: true } => [None, instance],
    }
}

/// The inputs of the old arm's two path predicates. Each is one read, taken in the order the
/// predicates test it, so the live source costs what the old code cost.
pub(in crate::gpu) trait ShSource {
    /// A core2 committer or recorder (`tune core2_ind` aside).
    fn card_path(&self) -> bool;
    fn core2_rec(&self) -> bool;
    /// `tune core2_ind` is not 0.
    fn core2_ind(&self) -> bool;
    /// `tune cpu_args_base`.
    fn cpu_args_tune(&self) -> bool;
    fn capturing(&self) -> bool;
    fn args_check_on(&self) -> bool;
    fn drawring(&self) -> bool;
    fn trace_args(&self) -> bool;
    fn exec_failed(&self) -> bool;
    fn fe2_on(&self) -> bool;
    fn exec_enabled(&self) -> bool;
    fn draw_parameters(&self) -> bool;
    /// The bound vertex program is known to need the CPU's argument words (a program lookup).
    fn cpu_args_program(&self) -> bool;
    /// The bound index buffer: (element size, INDEX_BUFFER_SIZE in indices, base address).
    fn index(&self) -> (Option<u32>, u32, u64);
}

/// Whether the core2 card can read an indirect draw's records (`bytes` from `rec`) and its index
/// buffer. Ok: the index size (0 for a non-indexed draw). Err: the sub-reason of an IndCpu
/// give-back, nothing read; `usize::MAX`: the card path is not on.
#[inline(always)]
pub(in crate::gpu) fn card_check(
    s: &impl ShSource, indexed: bool, vtx_loc: u32, inst_loc: u32, rec: u64, bytes: u64,
) -> Result<u32, usize> {
    use crate::gpu::core2::ind::{S_8BIT, S_DIAG, S_INDEX0, S_SGPR, S_SPAN, S_UNSUPPORTED};
    use crate::gpu::resident::{MIRROR_BASE, MIRROR_END};
    // (A recorder takes the card path under the rule the committer does: the walk plans these
    // draws as read on the card, so a recorder's register state must agree.)
    if !s.card_path() || !s.core2_ind() {
        return Err(usize::MAX);
    }
    let inside = |a: u64, n: u64| a >= MIRROR_BASE && a.saturating_add(n) <= MIRROR_END;
    if s.capturing() || s.args_check_on() || s.drawring() || s.trace_args() {
        return Err(S_DIAG);
    }
    let mut sz = 0;
    if indexed {
        let (size, count, base) = s.index();
        let Some(width) = size else { return Err(S_8BIT) };
        if count == 0 {
            return Err(S_INDEX0);
        }
        if !inside(base, count as u64 * width as u64) {
            return Err(S_SPAN);
        }
        sz = width;
    }
    if !inside(rec, bytes) {
        return Err(S_SPAN);
    }
    if !(vtx_loc == 0 && (inst_loc == 0 || (GS_USER_DATA..GS_USER_DATA + 32).contains(&inst_loc))) {
        return Err(S_SGPR);
    }
    if s.exec_failed() || !s.fe2_on() || !s.exec_enabled() || !s.draw_parameters() || s.cpu_args_program() {
        return Err(S_UNSUPPORTED);
    }
    Ok(sz)
}

/// Whether an indexed indirect draw whose arguments the CPU reads hands the start instance over
/// as Vulkan's first instance (`tune cpu_args_base`).
#[inline(always)]
pub(in crate::gpu) fn base_ok(s: &impl ShSource, vtx_loc: u32, inst_loc: u32) -> bool {
    s.cpu_args_tune()
        && vtx_loc == 0
        && (GS_USER_DATA..GS_USER_DATA + 32).contains(&inst_loc)
        && !s.exec_failed()
        && !s.capturing()
        && s.exec_enabled()
        && s.draw_parameters()
        && !s.cpu_args_program()
}

/// One read of every global the two predicates test, taken once for a part.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::gpu) struct ShGlobals {
    pub card_path: bool,
    pub core2_rec: bool,
    pub core2_ind: bool,
    pub cpu_args_tune: bool,
    pub capturing: bool,
    pub args_check_on: bool,
    pub drawring: bool,
    pub trace_args: bool,
    pub exec_failed: bool,
    pub fe2_on: bool,
    pub exec_enabled: bool,
    pub draw_parameters: bool,
}

/// What P3's program interface proves about a run's programs. `None`: not proved.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::gpu) struct ProgramFacts {
    /// `shaders::cpu_args_program` of the vertex program.
    pub cpu_args: Option<bool>,
    /// The vertex program uses its base-instance user word (the draw returns `NEEDS_CPU_ARGS`).
    pub uses_base_word: Option<bool>,
}

impl ProgramFacts {
    pub(in crate::gpu) const UNKNOWN: Self = Self { cpu_args: None, uses_base_word: None };
}

/// A member as the sealed walk holds it. The packet's location word is assumed 0 (Agc names no
/// locations); the live word is compared at the claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) struct ShMember {
    pub record: [u32; 5],
    pub rec_addr: u64,
    /// (index base, INDEX_BUFFER_SIZE, bits per index)
    pub index: (u64, u32, u32),
    /// The vertex stage's instance-offset location, as the old arm resolves it.
    pub inst_loc: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) enum ShStop {
    /// The path is not proved: a program fact is missing, the path is a fallback, or a core2
    /// recorder would stop on a refused card check.
    Unknown,
    /// The record runs past its index buffer, or there is no index size: the old arm drops it.
    IndexBounds,
}

struct Frozen<'a> {
    g: &'a ShGlobals,
    facts: ProgramFacts,
    index: (Option<u32>, u32, u64),
    unknown: std::cell::Cell<bool>,
}

impl ShSource for Frozen<'_> {
    fn card_path(&self) -> bool { self.g.card_path }
    fn core2_rec(&self) -> bool { self.g.core2_rec }
    fn core2_ind(&self) -> bool { self.g.core2_ind }
    fn cpu_args_tune(&self) -> bool { self.g.cpu_args_tune }
    fn capturing(&self) -> bool { self.g.capturing }
    fn args_check_on(&self) -> bool { self.g.args_check_on }
    fn drawring(&self) -> bool { self.g.drawring }
    fn trace_args(&self) -> bool { self.g.trace_args }
    fn exec_failed(&self) -> bool { self.g.exec_failed }
    fn fe2_on(&self) -> bool { self.g.fe2_on }
    fn exec_enabled(&self) -> bool { self.g.exec_enabled }
    fn draw_parameters(&self) -> bool { self.g.draw_parameters }
    fn cpu_args_program(&self) -> bool {
        self.facts.cpu_args.unwrap_or_else(|| {
            self.unknown.set(true);
            false
        })
    }
    fn index(&self) -> (Option<u32>, u32, u64) { self.index }
}

/// The SH writes the old arm would leave for `m`, decided from sealed data alone (no program
/// lookup, no CP read), in the old arm's order:
/// card, else CPU with the base-instance variant. Stops by name when the answer is not proved.
pub(in crate::gpu) fn sh_decide(
    g: &ShGlobals, facts: ProgramFacts, m: &ShMember,
) -> Result<[Option<(u32, u32)>; 2], ShStop> {
    let (base, count, bits) = m.index;
    let size = match bits / 8 { 2 => Some(2), 4 => Some(4), _ => None };
    let s = Frozen { g, facts, index: (size, count, base), unknown: std::cell::Cell::new(false) };
    let card = card_check(&s, true, 0, m.inst_loc, m.rec_addr, 20);
    if s.unknown.get() { return Err(ShStop::Unknown); }
    let path = match card {
        Ok(_) => DrawShPath::Card,
        // A core2 recorder gives a refused card draw back by stopping its executor.
        Err(_) if g.core2_rec && g.core2_ind => return Err(ShStop::Unknown),
        Err(_) => {
            let w = m.record;
            if (count != 0 && w[2] as u64 + w[0] as u64 > count as u64) || size.is_none() {
                return Err(ShStop::IndexBounds);
            }
            let ok = base_ok(&s, 0, m.inst_loc);
            if s.unknown.get() { return Err(ShStop::Unknown); }
            if !ok {
                DrawShPath::Cpu
            } else {
                match facts.uses_base_word {
                    Some(false) => DrawShPath::BaseInstance { fallback: false },
                    // A draw that needs the CPU's word writes the location late: not decided here.
                    _ => return Err(ShStop::Unknown),
                }
            }
        }
    };
    Ok(sh_writes(path, 0, m.inst_loc, m.record))
}

/// Commands a native part of `members` members can record: the 72 of the
/// complete walk plus 7 for each member (the walk's formula, with materials
/// bounded by runs and runs by members).
pub(in crate::gpu::native_pass) fn ops_need(members: usize) -> usize {
    72usize.saturating_add(members.saturating_mul(7))
}

/// The part of the part's arena words that does not depend on the P3 plan:
/// the base words plus 6 for each member. The descriptor words need P3.
pub(in crate::gpu::native_pass) fn words_known(members: usize) -> usize {
    16 + (COLOR_SLOTS + 2) * std::mem::size_of::<vk::RenderingAttachmentInfo<'_>>().div_ceil(8)
        + members.saturating_mul(6)
}

/// Before P3 a part's word need is unknown, so no part reserves in game. The
/// open step refuses it by name: `unheld`, `defer_room_short` (the ops alone
/// would take the list past what `recycle` keeps), else `room_unknown_p3`.
pub(in crate::gpu::native_pass) fn room_open(members: usize, snap: Option<RoomSnap>, ready: bool) -> Refusal {
    let Some(snap) = snap.filter(|_| ready) else { return Refusal::Unheld; };
    if snap.ops_len.saturating_add(ops_need(members)) > defer::RECYCLE_OPS {
        Refusal::DeferRoomShort
    } else {
        Refusal::RoomUnknownP3
    }
}

/// A reservation in the batch command list, made once before a part's first
/// claim. Nothing is returned to an allocator: dropping it is plain data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct Room {
    snap: RoomSnap,
    identity: Identity,
    handles: u64,
    /// A member of this part has been issued, so the walk's base ops are spent.
    issued: bool,
}

impl Held for Room {
    fn issued(&mut self) { self.issued = true; }
}

/// What the owner reads at a claim, to hold the reservation against.
/// `words_left` is the arena words the rest of the part still needs.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_pass) struct Live {
    pub identity: Identity,
    pub handles: u64,
    pub snap: Option<RoomSnap>,
    pub words_left: usize,
}

impl Room {
    /// Reserves for `members` members and `words` arena words, after the last
    /// step that can stop and before the first claim.
    pub(in crate::gpu::native_pass) fn reserve(
        identity: Identity, handles: u64, members: usize, words: usize,
    ) -> Result<Self, Refusal> {
        match defer::native_reserve(ops_need(members), words) {
            // The list reserved into is the claimed identity's command buffer: a part pushes through `cb` into
            // the list of the same buffer, so a different one would let `push_descriptors` fall through unrecorded.
            Ok(snap) if snap.cb != identity.command_buffer => Err(Refusal::RoomCbChanged),
            Ok(snap) => Ok(Self { snap, identity, handles, issued: false }),
            Err(RoomError::Unheld) => Err(Refusal::Unheld),
            Err(RoomError::Short) => Err(Refusal::DeferRoomShort),
        }
    }

    /// Checks, before the claim of `member` of a part ending at `end`, that
    /// the reservation still stands. The walk's 72 base ops count only before
    /// the first issued member; after it the rest need 7 per remaining member. Old state traffic between members has
    /// landed by now, and only this thread writes the list. Equal capacities
    /// with enough spare room mean the part's commands cannot reallocate.
    pub(in crate::gpu::native_pass) fn hold(&self, live: &Live, end: usize, member: usize) -> Result<(), Refusal> {
        let now = live.snap;
        if live.identity.batch != self.identity.batch || now.is_some_and(|now| now.generation != self.snap.generation) {
            return Err(Refusal::RoomBatchChanged);
        }
        if live.identity.command_buffer != self.identity.command_buffer || now.is_some_and(|now| now.cb != self.snap.cb) {
            return Err(Refusal::RoomCbChanged);
        }
        if live.identity.rendering != self.identity.rendering || live.identity.target != self.identity.target {
            return Err(Refusal::RoomRenderingChanged);
        }
        if live.handles != self.handles { return Err(Refusal::RoomHandlesChanged); }
        let Some(now) = now else { return Err(Refusal::Unheld); };
        if now.ops_cap != self.snap.ops_cap || now.words_cap != self.snap.words_cap { return Err(Refusal::RoomGrew); }
        let left = end.saturating_sub(member);
        let need = if self.issued { left.saturating_mul(7) } else { ops_need(left) };
        if now.ops_cap.saturating_sub(now.ops_len) < need
            || now.words_cap.saturating_sub(now.words_len) < live.words_left
        {
            return Err(Refusal::DeferRoomShort);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// P7: the recorder's side of the native claim. cp.rs implements it over its executor.

/// What the native draw samples: images of its programs, read as the rendering decision reads a
/// draw's bound stages. A depth attachment it samples refuses the claim (`target_sampled`).
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::gpu) struct NativeUses<'a> {
    pub sampled: &'a [vk::Image],
    /// Sampled through an R8_UINT view (the stencil aspect of a depth image).
    pub stencil_views: &'a [vk::Image],
    /// Guest ranges (address, bytes) its draws read through the CP, as the index buffers: an open
    /// CP write that touches one ends the rendering instance first.
    pub reads: &'a [(u64, u64)],
}

/// The rendering instance a part claimed: its identity, and whether the claim began it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) struct Claimed {
    pub identity: Identity,
    pub begun: bool,
}

/// What a hand-back gave: the register and state writes it applied to the CP, the state packets they
/// came from, and the record of a part that ended (`end`).
#[derive(Debug, Default)]
pub(in crate::gpu) struct HandBack {
    pub writes: u64,
    pub packets: u64,
    pub record: Option<super::span::SpanRecord>,
}

pub(in crate::gpu) trait C3Port {
    /// The globals of the old arm's path predicates, read now.
    fn sh_globals(&mut self) -> ShGlobals;
    /// The location word (BASE_VTX_LOC, START_INST_LOC) of the DRAW packet at `at`.
    fn live_location(&mut self, at: u64) -> u32;
    /// Takes the rendering instance for a depth-only native draw with these per-aspect writes.
    fn claim_rendering(&mut self, uses: &NativeUses<'_>, writes: [bool; 2]) -> Result<Claimed, Stopped>;
    /// Batch, command buffer, rendering instance and target as they stand now.
    fn identity(&mut self) -> Identity;
    /// The SH writes the old arm would have left, after the member's claim.
    fn apply_sh(&mut self, writes: [Option<(u32, u32)>; 2]);
    /// The part's first member, whose DRAW is at `at`, issues: the old core now skips the state packets of
    /// `record` and holds their writes until `hand_back`. The SH actions that follow go through the record.
    fn open_span(&mut self, record: super::span::SpanRecord, at: u64);
    /// A live context, SH or uconfig register of the CP.
    fn live_reg(&mut self, space: crate::gpu::cp::Space, index: u32) -> u32;
    /// The span met a state packet it did not expect: the part must end at its next member.
    fn span_broken(&mut self) -> bool;
    /// The recording ends before the part's last member: the span's range ends at `hi`, the DRAW of the
    /// last member that stays. A range already shorter is kept.
    fn bound_span(&mut self, hi: u64);
    /// Gives the CP what the span holds, in order (C3's half). `end` closes the span and returns its record.
    fn hand_back(&mut self, end: bool) -> HandBack;
    /// Records one member through the executor's command buffer, with its depth and stencil
    /// writes, then lets `attach` hand its settlement receipt to the witness batch.
    fn issue(&mut self, writes: [bool; 2], record: &mut dyn FnMut(vk::CommandBuffer),
        attach: &mut dyn FnMut(&mut Option<crate::gpu::native_pass::witness::Batch>));
    /// Restores the CP's and the executor's draw state after an issued prefix. Records nothing.
    fn close_graphics(&mut self);
}

/// The live registers of the old body's depth/stencil block (`draw_inner_body`), as a native depth-only
/// draw reads them: the two aspect flags are the bound format's, the rest are the context registers
/// (DB_Z_INFO 0x28040, DB_DEPTH_CONTROL 0x28800, DB_RENDER_CONTROL 0x28000, DB_STENCIL_CONTROL
/// 0x2842C, the stencil reference/mask words 0x28430 and 0x28434, DB_SHADER_CONTROL 0x2880C).
/// `export_tune` is `tune stencil_export 1`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::gpu) struct DsRegs {
    pub depth_aspect: bool,
    pub stencil_aspect: bool,
    pub zinfo: u32,
    pub dctl: u32,
    pub db_render: u32,
    pub sctl: u32,
    pub refm: u32,
    pub refm_bf: u32,
    pub shader_control: u32,
    pub export_tune: bool,
}

/// What the old body's depth/stencil block works out from `DsRegs` (C2W.23: the one decision, `DsRegs::facts`, that
/// `draw_inner_body` and the native part both use): the aspects the draw has, which of them it tests, writes or
/// clears, and the stencil reference words after the `stencil_export` tune.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) struct DsFacts {
    pub has_z: bool,
    pub has_s: bool,
    pub z_test: bool,
    pub z_write: bool,
    pub s_test: bool,
    pub s_write: bool,
    pub clear_z: bool,
    pub clear_s: bool,
    pub refm: u32,
    pub refm_bf: u32,
}

impl DsRegs {
    /// The old body's depth/stencil block: `has_z`, `has_s`, the tests, the write marks, the clears, and the stencil
    /// words as the old body reads them: `tune stencil_export 1` with a pixel shader that exports the stencil test
    /// value (DB_SHADER_CONTROL bit 1) replaces the low byte (the reference value) of both with 0. The write mask
    /// (bits 16 to 23) is never touched. Pure; no allocation, no lock.
    #[inline(always)]
    pub(in crate::gpu) fn facts(&self) -> DsFacts {
        let has_z = self.depth_aspect && self.zinfo & 3 != 0;
        let has_s = self.stencil_aspect;
        let z_test = has_z && self.dctl & 2 != 0;
        let z_write = z_test && self.dctl & 4 != 0;
        let s_test = has_s && self.dctl & 1 != 0;
        let (refm, refm_bf) = if self.export_tune && self.shader_control & 2 != 0 { (self.refm & !0xFF, self.refm_bf & !0xFF) } else { (self.refm, self.refm_bf) };
        let s_write = s_test && (refm | refm_bf) & 0x00FF_0000 != 0 && self.sctl & 0xFF_FFFF != 0;
        let clear_z = has_z && self.db_render & 1 != 0;
        let clear_s = has_s && self.db_render & 2 != 0;
        DsFacts { has_z, has_s, z_test, z_write, s_test, s_write, clear_z, clear_s, refm, refm_bf }
    }

    /// The old body's `z_write` and `s_write`.
    pub(in crate::gpu) fn writes(&self) -> [bool; 2] {
        let facts = self.facts();
        [facts.z_write, facts.s_write]
    }

    /// The `stencil_export` tune would change a stencil reference word a tested stencil uses.
    fn export_changes_words(&self) -> bool {
        let facts = self.facts();
        facts.s_test && (facts.refm, facts.refm_bf) != (self.refm, self.refm_bf)
    }
}

/// The native depth-only draw against the old body's depth decision, before anything is claimed: a
/// depth or stencil clear is a substitute draw, no depth or stencil test is no target, a draw whose
/// live write marks are both off records nothing in the old body (`no_ds_effect`), the marks the
/// part was opened with (the preset's) must be the live ones (`ds_writes_differ`), and a stencil
/// reference word the `stencil_export` tune would change is the old body's to draw
/// (`stencil_export_words`: the native words are the walk's, not the tuned ones).
pub(in crate::gpu) fn ds_decision(regs: &DsRegs, preset: [bool; 2]) -> Result<(), Refusal> {
    let facts = regs.facts();
    if facts.clear_z || facts.clear_s { return Err(Refusal::ClearSubstitution); }
    if !(facts.z_test || facts.s_test) { return Err(Refusal::Target); }
    let live = [facts.z_write, facts.s_write];
    if live == [false; 2] { return Err(Refusal::NoDsEffect); }
    if live != preset { return Err(Refusal::DsWritesDiffer); }
    if regs.export_changes_words() { return Err(Refusal::StencilExportWords); }
    Ok(())
}

/// Header field 6 and live SH registers are refusal witnesses. The selected
/// translation must supply its use of root independently.
pub(super) fn root_witness(
    length: u8, plan_uses_root: bool, expected: [u32; 2], live: impl FnOnce() -> [u32; 2],
) -> Result<(), Refusal> {
    match (length, plan_uses_root) {
        (0, false) => Ok(()),
        (2, true) if live() == expected => Ok(()),
        _ => Err(Refusal::Root),
    }
}

pub(super) fn live_witnesses(clip: u32, clamp: u32, shader: (u32, u32), viewport_equal: bool) -> Result<(), Refusal> {
    if clip >> 26 & 3 != 1 { return Err(Refusal::DepthClip); }
    if !viewport_equal { return Err(Refusal::Viewport); }
    if clamp != 0f32.to_bits() { return Err(Refusal::BiasClamp); }
    if shader.0 != shader.1 { return Err(Refusal::ShaderControl); }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Proof { Forward, Clean, Waited, Unknown, Absent }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RangeProof {
    pub address: u64,
    pub bytes: u32,
    pub proof: Proof,
}

/// The two snapshots are in the same root-outward plan order. The caller
/// builds the second one from final pointers and supplies its stable forward
/// generation. Newly covered reads must also go back to the old path.
pub(super) fn stable_reads(
    before: &[RangeProof], after: &[RangeProof], generation_stable: bool, b0_passed: bool,
) -> Result<(), Refusal> {
    if !generation_stable || before.len() != after.len() { return Err(Refusal::BindUnknown); }
    for (before, after) in before.iter().zip(after) {
        if before.proof == Proof::Absent { return Err(Refusal::BindRead); }
        if (before.address, before.bytes) != (after.address, after.bytes)
            || (before.proof == Proof::Forward) != (after.proof == Proof::Forward)
            || matches!(before.proof, Proof::Unknown)
        {
            return Err(Refusal::BindUnknown);
        }
        match after.proof {
            Proof::Forward if !b0_passed => return Err(Refusal::BindOverlay),
            Proof::Unknown => return Err(Refusal::BindUnknown),
            Proof::Absent => return Err(Refusal::BindRead),
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn witnessed_slot_bytes(bit: u8, byte: u32, len: u32) -> Result<(), Refusal> {
    let end = byte.checked_add(len).ok_or(Refusal::BindUnwitnessed)?;
    match bit {
        1 if (byte >= 0x2a0 && end <= 0x2b0) || (byte >= 0x978 && end <= 0x97c) => Ok(()),
        8 if end <= 0x2d0 => Ok(()),
        _ => Err(Refusal::BindUnwitnessed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::draw::Draw;
    use std::cell::Cell;
    use ash::vk::Handle;

    const TAG: Tag = Tag { slot: 2, serial: 9, recording: 12 };
    /// The command buffer is the one `CBS[0]` claims: `Room::reserve` holds the identity to the list it reserved in.
    const BATCH: Identity = Identity { batch: 1, command_buffer: 0x61, rendering: 3, target: 4 };
    const CLEAR: ClearState = ClearState { substitutes_draw: false, pending: false };

    fn preflight<R>(tag: Tag, members: Range<usize>, identity: Identity, clear: ClearState,
        prepare: impl FnOnce() -> Result<(Identity, Option<R>), Stopped>,
    ) -> Preflight<R> {
        let family = Family { rva: super::super::record::SHADOW_WALK, kind: 0, mask: 1, single_mask: true, draw_index: 0 };
        super::preflight(tag, family, members, identity, clear, &mut C2Price::new(false), |_| prepare())
    }

    #[test]
    fn t1_one_native_after_claim_or_one_old() {
        use crate::gpu::native_pass::packet::claim_native;
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
        let Preflight::Prepared(mut prepared) = preflight(TAG, 5..7, BATCH, CLEAR, || Ok((BATCH, Some(())))) else { panic!() };
        let draw = DrawWords([10, 4, 8, (-9i32) as u32, 0x4000_0320]);
        let issued = Cell::new(false);
        let consumed = AtomicU8::new(0);
        let mut price = C2Price::new(false);
        let native = prepared.issue(TAG, 5, draw, &mut price, |_| Ok(()), || claim_native(&consumed), |_, draw, _| {
            assert!(!issued.replace(true));
            assert_eq!(consumed.load(Relaxed), 0x11);
            assert_eq!(draw, Draw::Expanded(10, 4, 8, -9, 0x4000_0320));
        });
        assert!(issued.get());
        assert_eq!(native, RuntimeRoute::Issued);
        let old = preflight::<()>(TAG, 6..7, BATCH, CLEAR, || Ok((BATCH, None)));
        assert!(matches!(old, Preflight::Refused(Refusal::Capacity)));
        assert_eq!(prepared.issue(TAG, 6, draw, &mut price, |_| Ok(()), || claim_native(&consumed), |_, _, _| panic!()), RuntimeRoute::ClaimLost);
        assert_eq!(prepared.issue(TAG, 5, draw, &mut price, |_| Ok(()), || panic!(), |_, _, _| panic!()), RuntimeRoute::ClaimLost);
        assert_eq!(prepared.issue(Tag { recording: 13, ..TAG }, 6, draw, &mut price, |_| Ok(()), || panic!(), |_, _, _| panic!()), RuntimeRoute::Old);
    }

    #[test]
    fn t2_refusals_stale_flush_and_give_back_precede_claim() {
        for &reason in Refusal::ALL {
            let result = preflight::<()>(TAG, 0..3, BATCH, CLEAR, || Err(Stopped::Refused(reason)));
            assert!(matches!(result, Preflight::Refused(found) if found == reason));
        }
        let placements = Cell::new(0);
        let result = preflight(TAG, 0..3, BATCH, CLEAR, || {
            placements.set(placements.get() + 1);
            Ok((Identity { batch: 2, ..BATCH }, Some(())))
        });
        assert!(matches!(result, Preflight::Refused(Refusal::Target)));
        assert_eq!(placements.get(), 1);
        assert!(matches!(preflight::<()>(TAG, 0..3, BATCH, CLEAR, || Ok((BATCH, None))), Preflight::Refused(Refusal::Capacity)));
        assert!(matches!(preflight::<()>(TAG, 0..3, BATCH, CLEAR, || Err(Stopped::GiveBack)), Preflight::GiveBack));
    }

    #[test]
    fn t4_live_witnesses_only_refuse_and_never_read_unused_root() {
        assert_eq!(root_witness(0, false, [4, 8], || panic!()), Ok(()));
        assert_eq!(root_witness(0, true, [4, 8], || panic!()), Err(Refusal::Root));
        assert_eq!(root_witness(2, true, [4, 8], || [4, 8]), Ok(()));
        assert_eq!(root_witness(2, true, [4, 8], || [4, 9]), Err(Refusal::Root));
        assert_eq!(live_witnesses(1 << 26, 0, (0x43, 0x43), true), Ok(()));
        assert_eq!(live_witnesses(0, 0, (0x43, 0x43), true), Err(Refusal::DepthClip));
        assert_eq!(live_witnesses(1 << 26, 0, (0x43, 0x43), false), Err(Refusal::Viewport));
        assert_eq!(live_witnesses(1 << 26, 1 << 31, (0x43, 0x43), true), Err(Refusal::BiasClamp));
        assert_eq!(live_witnesses(1 << 26, 0, (0x43, 0x42), true), Err(Refusal::ShaderControl));
        assert_eq!(DRAWN.iter().find(|(name, _)| *name == "objects_layout_and_plan").unwrap().1, Source::A7Program);
    }

    #[test]
    fn t6_explicit_and_layered_pending_clear_have_distinct_old_routes() {
        for (clear, reason) in [
            (ClearState { substitutes_draw: true, pending: false }, Refusal::ClearSubstitution),
            (ClearState { substitutes_draw: false, pending: true }, Refusal::ClearPending),
        ] {
            let outcome = preflight::<()>(TAG, 0..3, BATCH, clear, || panic!());
            assert!(matches!(outcome, Preflight::Refused(found) if found == reason));
        }
    }

    #[test]
    fn t7_range_changes_and_lost_coverage_refuse_after_one_sync() {
        let root = RangeProof { address: 0x1000, bytes: 8, proof: Proof::Forward };
        let slot = RangeProof { address: 0x2000, bytes: 4, proof: Proof::Clean };
        let before = [root, slot];
        for (after, generation_stable, b0, expected) in [
            (before, true, true, Ok(())),
            ([root, RangeProof { proof: Proof::Waited, ..slot }], true, true, Ok(())),
            (before, true, false, Err(Refusal::BindOverlay)),
            (before, false, true, Err(Refusal::BindUnknown)),
            ([root, RangeProof { address: 0x3000, ..slot }], true, true, Err(Refusal::BindUnknown)),
            ([RangeProof { proof: Proof::Clean, ..root }, slot], true, true, Err(Refusal::BindUnknown)),
            ([root, RangeProof { proof: Proof::Unknown, ..slot }], true, true, Err(Refusal::BindUnknown)),
            ([root, RangeProof { proof: Proof::Absent, ..slot }], true, true, Err(Refusal::BindRead)),
        ] {
            let syncs = Cell::new(0);
            let run = preflight(TAG, 0..1, BATCH, CLEAR, || {
                syncs.set(syncs.get() + 1);
                stable_reads(&before, &after, generation_stable, b0).map_err(Stopped::Refused)?;
                Ok((BATCH, Some(())))
            });
            assert_eq!(syncs.get(), 1);
            match expected {
                Ok(()) => assert!(matches!(run, Preflight::Prepared(_))),
                Err(reason) => assert!(matches!(run, Preflight::Refused(found) if found == reason)),
            }
        }
        assert_eq!(witnessed_slot_bytes(1, 0x2a0, 16), Ok(()));
        assert_eq!(witnessed_slot_bytes(1, 0x978, 4), Ok(()));
        assert_eq!(witnessed_slot_bytes(1, 0x2ac, 8), Err(Refusal::BindUnwitnessed));
        assert_eq!(witnessed_slot_bytes(8, 0x2cc, 4), Ok(()));
        assert_eq!(witnessed_slot_bytes(8, 0x2d0, 4), Err(Refusal::BindUnwitnessed));
    }

    #[test]
    fn p7_a_member_past_the_end_closes_the_part_by_name_once() {
        let Preflight::Prepared(mut prepared) = preflight(TAG, 5..7, BATCH, CLEAR, || Ok((BATCH, Some(())))) else { panic!() };
        let mut price = C2Price::new(false);
        assert_eq!(prepared.issue(TAG, 5, DRAW, &mut price, |_| Ok(()), || true, |_, _, _| ()), RuntimeRoute::Issued);
        assert_eq!(prepared.early_close(), None);
        // The recorder was extended: member 7 is past the part. It is old, and nothing is claimed or rechecked.
        assert_eq!(prepared.issue(TAG, 7, DRAW, &mut price, |_| panic!("rechecked"), || panic!("claimed"), |_, _, _| panic!("emitted")),
            RuntimeRoute::Old);
        assert_eq!(prepared.early_close(), Some(Refusal::PartExtended));
        assert_eq!(prepared.early_close(), None, "close is reported once");
        // A member before the part, or of another recording, closes nothing.
        let Preflight::Prepared(mut other) = preflight(TAG, 5..7, BATCH, CLEAR, || Ok((BATCH, Some(())))) else { panic!() };
        assert_eq!(other.issue(TAG, 4, DRAW, &mut price, |_| panic!(), || panic!(), |_, _, _| panic!()), RuntimeRoute::Old);
        assert_eq!(other.issue(Tag { recording: 13, ..TAG }, 8, DRAW, &mut price, |_| panic!(), || panic!(), |_, _, _| panic!()), RuntimeRoute::Old);
        assert_eq!(other.early_close(), None);
    }

    const CBS: [u64; 2] = [0x61, 0x62];
    const HANDLES: u64 = 9;
    const WORDS: usize = 24;

    fn cb() -> vk::CommandBuffer { vk::CommandBuffer::from_raw(CBS[0]) }

    fn claim_and_reserve() -> Room {
        defer::claim(CBS.map(vk::CommandBuffer::from_raw));
        Room::reserve(BATCH, HANDLES, 3, 4 * WORDS).unwrap()
    }

    fn live() -> Live {
        Live { identity: BATCH, handles: HANDLES, snap: defer::native_snapshot(), words_left: WORDS }
    }

    fn room_part(room: Room) -> Prepared<Room> {
        let Preflight::Prepared(prepared) = preflight(TAG, 0..3, BATCH, CLEAR, || Ok((BATCH, Some(room)))) else { panic!() };
        prepared
    }

    const DRAW: DrawWords = DrawWords([1, 1, 0, 0, 0]);

    /// Member 0 issues under a standing reservation. Then `make` changes the
    /// world and member 1 must stay old, unclaimed, for `expected`, and so must member 2.
    fn closed_case(make: impl FnOnce() -> Live, expected: Refusal) {
        let room = claim_and_reserve();
        let mut prepared = room_part(room);
        let mut price = C2Price::new(false);
        let emitted = Cell::new(0);
        assert_eq!(prepared.issue(TAG, 0, DRAW, &mut price, |r| r.hold(&live(), 3, 0), || true, |_, _, _| emitted.set(1)),
            RuntimeRoute::Issued);
        assert_eq!(prepared.early_close(), None);
        let changed = make();
        assert_eq!(prepared.issue(TAG, 1, DRAW, &mut price, |r| r.hold(&changed, 3, 1), || panic!("claimed"),
            |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        assert_eq!(prepared.early_close(), Some(expected));
        assert_eq!(prepared.early_close(), None, "close is reported once");
        assert_eq!(prepared.issue(TAG, 2, DRAW, &mut price, |_| panic!("rechecked"), || panic!("claimed"),
            |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        assert_eq!(emitted.get(), 1);
        let _ = defer::release();
    }

    #[test]
    fn room_holds_at_every_claim_while_nothing_changes() {
        let room = claim_and_reserve();
        let mut prepared = room_part(room);
        let mut price = C2Price::new(false);
        for member in 0..3 {
            assert_eq!(prepared.issue(TAG, member, DRAW, &mut price, |r| r.hold(&live(), 3, member), || true, |_, _, _| ()),
                RuntimeRoute::Issued);
        }
        assert_eq!(prepared.early_close(), None);
        let _ = defer::release();
    }

    #[test]
    fn room_closes_by_name_before_the_claim_on_each_change() {
        closed_case(|| Live { identity: Identity { batch: 2, ..BATCH }, ..live() }, Refusal::RoomBatchChanged);
        closed_case(|| {
            let mut now = live();
            now.snap.as_mut().unwrap().generation += 1;
            now
        }, Refusal::RoomBatchChanged);
        closed_case(|| {
            let _ = defer::release();
            defer::claim([vk::CommandBuffer::from_raw(0x71), vk::CommandBuffer::from_raw(0x72)]);
            live()
        }, Refusal::RoomBatchChanged);
        closed_case(|| {
            let mut now = live();
            now.snap.as_mut().unwrap().cb = 0x99;
            now
        }, Refusal::RoomCbChanged);
        closed_case(|| Live { identity: Identity { rendering: 30, ..BATCH }, ..live() }, Refusal::RoomRenderingChanged);
        closed_case(|| Live { identity: Identity { target: 40, ..BATCH }, ..live() }, Refusal::RoomRenderingChanged);
        closed_case(|| Live { handles: HANDLES + 1, ..live() }, Refusal::RoomHandlesChanged);
        closed_case(|| {
            let _ = defer::release();
            live()
        }, Refusal::Unheld);
        closed_case(|| {
            // Old state traffic outgrew the reservation.
            let before = defer::native_snapshot().unwrap().ops_cap;
            while defer::native_snapshot().unwrap().ops_cap == before {
                assert!(defer::checkpoint(cb(), 1));
            }
            live()
        }, Refusal::RoomGrew);
        closed_case(|| {
            // Old state traffic spent the spare room without growing the list.
            // Member 0 has issued, so members 1 and 2 need 7 ops each.
            while {
                let snap = defer::native_snapshot().unwrap();
                snap.ops_cap - snap.ops_len >= 2 * 7
            } {
                assert!(defer::checkpoint(cb(), 1));
            }
            live()
        }, Refusal::DeferRoomShort);
        closed_case(|| Live { words_left: usize::MAX, ..live() }, Refusal::DeferRoomShort);
    }

    #[test]
    fn room_exact_size_holds_after_member_zero_spends_the_base_ops() {
        const M: usize = 3;
        let snap = |ops_len, ops_cap| RoomSnap { generation: 1, cb: 5, ops_len, ops_cap, words_len: 0, words_cap: 64 };
        let room = |ops_cap| Room { snap: snap(0, ops_cap), identity: BATCH, handles: HANDLES, issued: false };
        let live = |ops_len, ops_cap| Live { identity: BATCH, handles: HANDLES, snap: Some(snap(ops_len, ops_cap)), words_left: 8 };
        let exact = ops_need(M);
        // Exact size: member 0 issues and consumes its 72 + 7, then member 1 and 2 hold.
        let mut prepared = room_part(room(exact));
        let mut price = C2Price::new(false);
        assert_eq!(prepared.issue(TAG, 0, DRAW, &mut price, |r| r.hold(&live(0, exact), M, 0), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.issue(TAG, 1, DRAW, &mut price, |r| r.hold(&live(72 + 7, exact), M, 1), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.issue(TAG, 2, DRAW, &mut price, |r| r.hold(&live(72 + 14, exact), M, 2), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.early_close(), None);
        // One op short after member 0: member 1 closes the part as defer_room_short.
        let mut prepared = room_part(room(exact));
        assert_eq!(prepared.issue(TAG, 0, DRAW, &mut price, |r| r.hold(&live(0, exact), M, 0), || true, |_, _, _| ()),
            RuntimeRoute::Issued);
        assert_eq!(prepared.issue(TAG, 1, DRAW, &mut price, |r| r.hold(&live(72 + 7 + 1, exact), M, 1), || panic!("claimed"),
            |_, _, _| panic!("emitted")), RuntimeRoute::Old);
        assert_eq!(prepared.early_close(), Some(Refusal::DeferRoomShort));
        // Before any issue the base ops still count: one op short refuses member 0.
        assert_eq!(room(exact).hold(&live(1, exact), M, 0), Err(Refusal::DeferRoomShort));
        assert_eq!(room(exact).hold(&live(0, exact), M, 0), Ok(()));
    }

    #[test]
    fn room_open_refuses_before_p3_by_name() {
        let snap = |ops_len| Some(RoomSnap { generation: 1, cb: 5, ops_len, ops_cap: 2 << 20, words_len: 0, words_cap: 0 });
        assert_eq!(room_open(3, None, true), Refusal::Unheld);
        assert_eq!(room_open(3, snap(0), false), Refusal::Unheld);
        assert_eq!(room_open(3, snap(0), true), Refusal::RoomUnknownP3);
        assert_eq!(room_open(usize::MAX, snap(0), true), Refusal::DeferRoomShort);
        let members = 100;
        let edge = defer::RECYCLE_OPS - ops_need(members);
        assert_eq!(room_open(members, snap(edge), true), Refusal::RoomUnknownP3);
        assert_eq!(room_open(members, snap(edge + 1), true), Refusal::DeferRoomShort);
        assert_eq!((ops_need(0), ops_need(3)), (72, 93));
        assert_eq!(words_known(3) - words_known(0), 18);
    }

    #[test]
    fn room_reserve_names_an_unclaimed_list_and_a_list_past_the_caps() {
        assert_eq!(Room::reserve(BATCH, HANDLES, 3, WORDS), Err(Refusal::Unheld));
        defer::claim(CBS.map(vk::CommandBuffer::from_raw));
        assert_eq!(Room::reserve(BATCH, HANDLES, 1 << 20, WORDS), Err(Refusal::DeferRoomShort));
        assert!(Room::reserve(BATCH, HANDLES, 3, WORDS).is_ok());
        defer::abandon();
    }

    #[test]
    fn room_reserve_refuses_a_command_buffer_that_is_not_the_claimed_one() {
        defer::claim(CBS.map(vk::CommandBuffer::from_raw));
        let room = Room::reserve(BATCH, HANDLES, 3, WORDS).unwrap();
        assert_eq!(room.snap.cb, BATCH.command_buffer);
        let before = defer::native_snapshot().unwrap();
        // The prologue's buffer (the second claim), another buffer, and none: refused by name, nothing written.
        for cb in [CBS[1], 0x99, 0] {
            let other = Identity { command_buffer: cb, ..BATCH };
            assert_eq!(Room::reserve(other, HANDLES, 3, WORDS), Err(Refusal::RoomCbChanged), "{cb:#x}");
            // Through the preflight the refusal is the part's, and no `Prepared` exists to claim a member.
            let part = preflight(TAG, 0..3, other, CLEAR, || {
                let room = Room::reserve(other, HANDLES, 3, WORDS).map_err(Stopped::Refused)?;
                Ok((other, Some(room)))
            });
            assert!(matches!(part, Preflight::Refused(Refusal::RoomCbChanged)));
        }
        let after = defer::native_snapshot().unwrap();
        assert_eq!((after.ops_len, after.words_len), (before.ops_len, before.words_len));
        // The same identity with the unclaimed (unreserved) order of the checks: an unclaimed list is still `unheld` first.
        defer::abandon();
        assert_eq!(Room::reserve(Identity { command_buffer: 0x99, ..BATCH }, HANDLES, 3, WORDS), Err(Refusal::Unheld));
    }

    /// Every register combination of the depth decision's grid: aspects, DB_DEPTH_CONTROL modes, clears, stencil
    /// masks and words, the exporting shader and the `stencil_export` tune. 2304 of them, in a fixed order.
    fn ds_grid(mut each: impl FnMut(DsRegs)) {
        for (depth_aspect, stencil_aspect, zinfo) in [(true, false, 3), (true, true, 3), (true, false, 0), (false, true, 0)] {
            for dctl in [0, 1, 2, 3, 6, 7, 5, 4] {
                for db_render in [0, 1, 2] {
                    for (sctl, refm, refm_bf) in [(0, 0, 0), (0xFF_FFFF, 0x00FF_0000, 0), (0xFF_FFFF, 0x0000_00FF, 0),
                        (0xFF_FFFF, 0x00FF_00FF, 0), (0xFF_FFFF, 0, 0x00FF_0000), (0, 0x00FF_0000, 0)]
                    {
                        for (shader_control, export_tune) in [(0, false), (2, false), (0, true), (2, true)] {
                            each(DsRegs { depth_aspect, stencil_aspect, zinfo, dctl, db_render, sctl, refm, refm_bf, shader_control, export_tune });
                        }
                    }
                }
            }
        }
    }

    /// The decision's outputs for the golden table: its booleans in one byte (z_write, s_write, clear_z, clear_s, z_test,
    /// s_test, has_z, has_s from bit 0 up) and the stencil words it used.
    fn outputs(r: &DsRegs) -> (u8, u32, u32) {
        let f = r.facts();
        let bits = [f.z_write, f.s_write, f.clear_z, f.clear_s, f.z_test, f.s_test, f.has_z, f.has_s];
        (bits.iter().enumerate().fold(0u8, |byte, (i, &bit)| byte | (bit as u8) << i), f.refm, f.refm_bf)
    }

    /// C2W.23: the old body's depth block over the whole grid (2304 combinations, one byte each: z_write, s_write, clear_z,
    /// clear_s, z_test, s_test, has_z, has_s from bit 0 up), recorded from the old block in `draw_inner_body` as it stood before the extraction (the restated copies this file held before), and an
    /// FNV-1a hash of the stencil words it used (the tuned pair, little-endian, for every combination in turn). `outputs` is
    /// the only thing that changed when the block became `DsRegs::facts`: this table and its hash did not.
    const GOLDEN: &str = concat!(
        "404040404040404040404040404040404040404040404040444444444444444444444444444444444444444444444444",
        "404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040",
        "444444444444444444444444444444444444444444444444404040404040404040404040404040404040404040404040",
        "505050505050505050505050505050505050505050505050545454545454545454545454545454545454545454545454",
        "505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050505050",
        "545454545454545454545454545454545454545454545454505050505050505050505050505050505050505050505050",
        "515151515151515151515151515151515151515151515151555555555555555555555555555555555555555555555555",
        "515151515151515151515151515151515151515151515151515151515151515151515151515151515151515151515151",
        "555555555555555555555555555555555555555555555555515151515151515151515151515151515151515151515151",
        "404040404040404040404040404040404040404040404040444444444444444444444444444444444444444444444444",
        "404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040404040",
        "444444444444444444444444444444444444444444444444404040404040404040404040404040404040404040404040",
        "c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4",
        "c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8e0e0e0e0e2e2e2e2e0e0e0e0e2e2e2e2e2e2e2e2e0e0e0e0",
        "e4e4e4e4e6e6e6e6e4e4e4e4e6e6e6e6e6e6e6e6e4e4e4e4e8e8e8e8eaeaeaeae8e8e8e8eaeaeaeaeaeaeaeae8e8e8e8",
        "d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4",
        "d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d8f0f0f0f0f2f2f2f2f0f0f0f0f2f2f2f2f2f2f2f2f0f0f0f0",
        "f4f4f4f4f6f6f6f6f4f4f4f4f6f6f6f6f6f6f6f6f4f4f4f4f8f8f8f8fafafafaf8f8f8f8fafafafafafafafaf8f8f8f8",
        "d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5",
        "d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9d9f1f1f1f1f3f3f3f3f1f1f1f1f3f3f3f3f3f3f3f3f1f1f1f1",
        "f5f5f5f5f7f7f7f7f5f5f5f5f7f7f7f7f7f7f7f7f5f5f5f5f9f9f9f9fbfbfbfbf9f9f9f9fbfbfbfbfbfbfbfbf9f9f9f9",
        "e0e0e0e0e2e2e2e2e0e0e0e0e2e2e2e2e2e2e2e2e0e0e0e0e4e4e4e4e6e6e6e6e4e4e4e4e6e6e6e6e6e6e6e6e4e4e4e4",
        "e8e8e8e8eaeaeaeae8e8e8e8eaeaeaeaeaeaeaeae8e8e8e8c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0",
        "c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8c8",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080",
        "888888888888888888888888888888888888888888888888a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0",
        "a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0a8a8a8a8aaaaaaaaa8a8a8a8aaaaaaaaaaaaaaaaa8a8a8a8",
        "808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080",
        "888888888888888888888888888888888888888888888888a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0",
        "a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0a8a8a8a8aaaaaaaaa8a8a8a8aaaaaaaaaaaaaaaaa8a8a8a8",
        "808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080",
        "888888888888888888888888888888888888888888888888a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0",
        "a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0a8a8a8a8aaaaaaaaa8a8a8a8aaaaaaaaaaaaaaaaa8a8a8a8",
        "a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0a0a0a0a0a2a2a2a2a0a0a0a0a2a2a2a2a2a2a2a2a0a0a0a0",
        "a8a8a8a8aaaaaaaaa8a8a8a8aaaaaaaaaaaaaaaaa8a8a8a8808080808080808080808080808080808080808080808080",
        "808080808080808080808080808080808080808080808080888888888888888888888888888888888888888888888888",
    );
    const GOLDEN_WORDS: u64 = 0x97472aa960945d25;

    #[test]
    fn c2w_23_depth_block_outputs_are_the_recorded_old_ones() {
        let (mut table, mut hash, mut n) = (String::new(), 0xcbf2_9ce4_8422_2325u64, 0);
        ds_grid(|regs| {
            let (byte, refm, refm_bf) = outputs(&regs);
            table.push_str(&format!("{byte:02x}"));
            for word in [refm, refm_bf] { for b in word.to_le_bytes() { hash = (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3); } }
            n += 1;
        });
        assert_eq!(n, 2304);
        assert_eq!(GOLDEN.len(), 2 * n);
        // (Compared in rows of 48 combinations, so a failure names the first row that changed.)
        for (row, (got, want)) in table.as_bytes().chunks(96).zip(GOLDEN.as_bytes().chunks(96)).enumerate() {
            assert_eq!(std::str::from_utf8(got), std::str::from_utf8(want), "row {row}");
        }
        assert_eq!(hash, GOLDEN_WORDS);
    }

    #[test]
    fn c2w_20_1_native_depth_decision_agrees_with_the_old_one_or_refuses() {
        let mut agreed = 0;
        let mut refused = [0usize; 5];
        ds_grid(|regs| {
            let facts = regs.facts();
            let old = [facts.z_write, facts.s_write];
            let records = facts.z_write || facts.s_write || facts.clear_z || facts.clear_s;
            assert_eq!(regs.writes(), old, "{regs:?}");
            for preset in [[false; 2], [true, false], [false, true], [true; 2]] {
                match ds_decision(&regs, preset) {
                    Ok(()) => {
                        // Native claims only a draw the old body records, with the same marks and words.
                        assert!(records && old == preset && !regs.export_changes_words(), "{regs:?} {preset:?}");
                        agreed += 1;
                    }
                    Err(Refusal::StencilExportWords) => { assert!(records && old == preset && regs.export_changes_words(), "{regs:?}"); refused[4] += 1; }
                    Err(Refusal::NoDsEffect) => { assert!(!records, "{regs:?}"); refused[0] += 1; }
                    Err(Refusal::DsWritesDiffer) => { assert!(records && old != preset, "{regs:?} {preset:?}"); refused[1] += 1; }
                    Err(Refusal::ClearSubstitution) => refused[2] += 1,
                    Err(Refusal::Target) => { assert!(!records || regs.db_render != 0, "{regs:?}"); refused[3] += 1; }
                    Err(other) => panic!("{other:?}"),
                }
                // The old body records nothing: native never claims.
                if !records { assert!(ds_decision(&regs, preset).is_err(), "{regs:?}"); }
            }
        });
        assert!(agreed > 0 && refused.iter().all(|&n| n > 0), "{agreed} {refused:?}");
    }

    #[test]
    fn c2w_20_1_no_write_z_only_stencil_only_both_and_the_stencil_export_tune() {
        let base = DsRegs { depth_aspect: true, stencil_aspect: true, zinfo: 3, dctl: 3, sctl: 0xFF_FFFF, refm: 0x00FF_00FF, ..Default::default() };
        // Test on, no write (mode F, or a preset with no z write and no stencil write): records nothing.
        let none = DsRegs { dctl: 2, refm: 0, ..base };
        assert_eq!((none.writes(), none.facts().z_test), ([false; 2], true));
        assert_eq!(ds_decision(&none, [false; 2]), Err(Refusal::NoDsEffect));
        assert_eq!(ds_decision(&none, [true, false]), Err(Refusal::NoDsEffect));
        let z_only = DsRegs { dctl: 6, refm: 0, ..base };
        assert_eq!(ds_decision(&z_only, [true, false]), Ok(()));
        let s_only = DsRegs { dctl: 1, ..base };
        assert_eq!(ds_decision(&s_only, [false, true]), Ok(()));
        let both = DsRegs { dctl: 7, ..base };
        assert_eq!(ds_decision(&both, [true; 2]), Ok(()));
        // The tune replaces the low reference byte only: the write mask bits stay, so the marks stay,
        // but the words change, so native refuses by name when a tested stencil's word would change.
        let exports = DsRegs { dctl: 1, shader_control: 2, ..base };
        assert_eq!(exports.writes(), [false, true]);
        assert_eq!(ds_decision(&exports, [false, true]), Ok(()));
        assert_eq!(ds_decision(&DsRegs { export_tune: true, ..exports }, [false, true]), Err(Refusal::StencilExportWords));
        assert_eq!(DsRegs { export_tune: true, ..exports }.writes(), [false, true]);
        // Tune on, no exporting shader, or a word with a zero low byte: nothing changes.
        assert_eq!(ds_decision(&DsRegs { export_tune: true, shader_control: 0, ..exports }, [false, true]), Ok(()));
        assert_eq!(ds_decision(&DsRegs { export_tune: true, refm: 0x00FF_0000, ..exports }, [false, true]), Ok(()));
        // The tune with the stencil not tested changes no word the draw uses.
        assert_eq!(ds_decision(&DsRegs { export_tune: true, dctl: 6, shader_control: 2, ..base }, [true, false]), Ok(()));
    }

    #[test]
    fn c2w_20_1_marks_that_differ_from_the_preset_refuse_in_both_directions() {
        // Over-mark: the preset marks z write (z enable and write bit) but the surface has no depth
        // (DB_Z_INFO format 0), so the old z_write is false; stencil still writes.
        let no_z = DsRegs { depth_aspect: true, stencil_aspect: true, zinfo: 0, dctl: 7, sctl: 0xFF_FFFF, refm: 0x00FF_0000, ..Default::default() };
        assert_eq!(no_z.writes(), [false, true]);
        assert_eq!(ds_decision(&no_z, [true, true]), Err(Refusal::DsWritesDiffer));
        // Over-mark: stencil enabled in the preset, but a zero stencil control: the old s_write is false.
        let zero_sctl = DsRegs { depth_aspect: true, stencil_aspect: true, zinfo: 3, dctl: 7, sctl: 0, refm: 0x00FF_0000, ..Default::default() };
        assert_eq!(zero_sctl.writes(), [true, false]);
        assert_eq!(ds_decision(&zero_sctl, [true, true]), Err(Refusal::DsWritesDiffer));
        // Over-mark: no write mask in the reference words.
        let no_mask = DsRegs { sctl: 0xFF_FFFF, refm: 0x0000_FFFF, refm_bf: 0x0000_00FF, ..zero_sctl };
        assert_eq!(no_mask.writes(), [true, false]);
        assert_eq!(ds_decision(&no_mask, [true, true]), Err(Refusal::DsWritesDiffer));
        // Under-mark: the preset marks no stencil write, the live registers write it.
        let live = DsRegs { sctl: 0xFF_FFFF, refm: 0x00FF_0000, ..zero_sctl };
        assert_eq!(live.writes(), [true, true]);
        assert_eq!(ds_decision(&live, [true, false]), Err(Refusal::DsWritesDiffer));
        // Under-mark: the preset marks no depth write (write bit clear in a mode-F-like preset), live writes it.
        assert_eq!(ds_decision(&live, [false, true]), Err(Refusal::DsWritesDiffer));
        assert_eq!(ds_decision(&live, [true, true]), Ok(()));
    }
}
