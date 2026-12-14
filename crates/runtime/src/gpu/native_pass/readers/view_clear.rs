//! Viewport, scissor and clear reader group (WD-READERS section 2).
//!
//! Level 1 only: every setter below is observed at its entry or at one
//! instruction inside its caller, and the value is taken from the call's own
//! arguments or from the title's own structure read in place (class 1). The
//! group never writes another group's state. The pass reader consumes the
//! ordered clear events through `State::clears` and `State::clear_aspects`.
//!
//! What the title does at each site (round 8 disassembly of the shipped image):
//! - `+912040` reads the target owner's width and height at `+0x264/+0x268`
//!   and tail-calls the viewport setter with `(0, 0, w, h)`.
//! - `+911e70` takes `ESI,EDX,ECX,R8D = x0,y0,x1,y1`, stores them at
//!   `E+0xa8..+0xb4` with Z scale/offset `1.0, 0.0` at `E+0xb8/+0xbc`, then
//!   builds the local scissor from the low 15 bits of the same four values.
//!   A viewport cache hit still reaches the scissor comparison.
//! - `+913f10` takes the alternate depth-target path only when the owner byte
//!   at `+0x1e3` has bit 5 set. It then sets `(0, 0, w, h)` from the owner dword
//!   at `+0x250` (`w = (v & 0x3fff) + 1`, `h = ((v >> 16) & 0x3fff) + 1`) with
//!   Z scale/offset `0.5, 0.5`. It does not touch the scissor.
//! - `+992fdf` is reached only with the scissor override enabled. The object in
//!   `RAX` holds `x0,x1,y0,y1` at `+0x3c/+0x40/+0x44/+0x48`; `R15` is `E`.
//! - `+ddb750` (push) and `+ddb990` (pop) work on a clip stack owned by `RDI`
//!   (begin `+0x1e8`, end `+0x1f0`, 16-byte entries `x0,x1,y0,y1`). Push takes
//!   `ESI,ECX,EDX,R8D = x0,x1,y0,y1`, intersects them with the top entry
//!   (unsigned max of the low edges, min of the high edges) and sets the
//!   scissor. `E` is the qword at the holder pointer, `R9` for push and `RSI`
//!   for pop. Pop restores the entry below the top, or `(0, 0, 0x4000, 0x4000)`
//!   when the stack becomes empty.
//! - `+9133f0` takes `E=RDI`, flags `ESI` (bit 0 color, bit 1 depth, bit 2
//!   stencil), stencil `EDX`, color lanes `XMM0/XMM1` and depth `XMM2`. The title
//!   unpacks the color as `[xmm0.l0, xmm1.l0, xmm0.l1, xmm1.l1]`. The depth and
//!   stencil path runs only when the bound depth owner `E+0xa0` is non-null.
//!   An absent depth request is `-1.0`; a depth below zero or NaN, or a stencil
//!   argument with its sign bit set, means that aspect is not cleared. The title
//!   passes `1.0 - depth` on. Color clears every non-null slot of `E+0x20..0x60`.

use super::super::game::TraceId;
use super::sites::{Abi, Fingerprint, HookArgs};
use super::state::{Loss, NO_SETTER};
use super::types::{
    Capture, CaptureFailure, ClearEvent, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value,
};

const ONE_BITS: u32 = 0x3f80_0000;
const HALF_BITS: u32 = 0x3f00_0000;
const ZERO_BITS: u32 = 0;
const LOW15: u32 = 0x7fff;
const EMPTY_CLIP: [u32; 4] = [0, 0x4000, 0, 0x4000];
const RING: usize = 4;
const MAX_CLIP_DEPTH: u64 = 4096;

const RDI: usize = 7;
const RSI: usize = 6;
const RDX: usize = 2;
const RCX: usize = 1;
const RAX: usize = 0;
const R8: usize = 8;
const R9: usize = 9;
const R15: usize = 15;

const NO_VIEWPORT_LOWER: LowerLeaf = LowerLeaf::Missing("viewport_witness_leaf_missing");
const NO_SCISSOR_LOWER: LowerLeaf = LowerLeaf::Missing("scissor_witness_leaf_missing");
const NO_CLEAR_LOWER: LowerLeaf = LowerLeaf::Missing("clear_witness_leaf_missing");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen<T> {
    Unset,
    Read(T),
    Bad(&'static str),
}

impl<T> Default for Seen<T> {
    fn default() -> Self {
        Self::Unset
    }
}

impl<T: Copy> Seen<T> {
    fn leaf(self, field: &Field, value: impl FnOnce(T) -> Value) -> FieldState<Value> {
        match self {
            Self::Unset => FieldState::Unseen,
            Self::Bad(reason) => FieldState::Unreadable(TraceId { reason, next_rva: field.next_rva }),
            Self::Read(found) => FieldState::Read(value(found)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Viewport {
    /// `x0, y0, x1, y1` as the title stores them at `E+0xa8..+0xb4`.
    rect: [i32; 4],
    /// Z scale and offset bits as the title stores them at `E+0xb8/+0xbc`.
    z: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Writer {
    Local = 1,
    Override = 2,
    ClipPush = 3,
    ClipPop = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scissor {
    /// `x0, y0, x1, y1`, each the low 15 bits the title keeps.
    rect: [u32; 4],
    /// The last setter that wrote the title's scissor cache at `E+0xc0`.
    writer: Writer,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Guard {
    known: bool,
    color_slots: u8,
    depth_bound: bool,
}

const NO_CLEAR: ClearEvent = ClearEvent { sequence: 0, flags: 0, color_bits: [0; 4], depth_bits: 0, stencil: 0 };

#[derive(Clone, Copy, Debug, PartialEq)]
struct Clears {
    total: u16,
    events: [ClearEvent; RING],
    guards: [Guard; RING],
}

impl Default for Clears {
    fn default() -> Self {
        Self { total: 0, events: [NO_CLEAR; RING], guards: [Guard::default(); RING] }
    }
}

impl Clears {
    fn push(&mut self, event: ClearEvent, guard: Guard) {
        let index = usize::from(self.total);
        if index < RING {
            self.events[index] = event;
            self.guards[index] = guard;
        }
        self.total = self.total.saturating_add(1);
    }

    fn overflowed(&self) -> bool {
        usize::from(self.total) > RING
    }

    fn last(&self) -> Option<usize> {
        usize::from(self.total).checked_sub(1).filter(|&index| index < RING)
    }
}

/// One encoder generation's viewport, scissor and clear state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(in crate::gpu::native_pass) struct State {
    viewport: Seen<Viewport>,
    target: Seen<(u32, u32)>,
    scissor: Seen<Scissor>,
    clip_depth: Seen<u32>,
    clears: Clears,
}

super::state::version_fields!(
    viewport: Seen<Viewport>,
    target: Seen<(u32, u32)>,
    scissor: Seen<Scissor>,
    clip_depth: Seen<u32>,
    clears: Clears,
);

impl State {
    fn set_rect_viewport(&mut self, rect: [i32; 4]) {
        self.viewport = Seen::Read(Viewport { rect, z: [ONE_BITS, ZERO_BITS] });
        self.scissor = Seen::Read(Scissor { rect: low15(rect.map(|v| v as u32)), writer: Writer::Local });
    }

    fn set_alternate_viewport(&mut self, width: u32, height: u32) {
        self.viewport = Seen::Read(Viewport { rect: [0, 0, width as i32, height as i32], z: [HALF_BITS, HALF_BITS] });
    }

    fn set_override(&mut self, entry: [u32; 4]) {
        self.scissor = Seen::Read(Scissor { rect: entry_scissor(entry), writer: Writer::Override });
    }

    fn set_clip_push(&mut self, depth_after: u32, entry: [u32; 4]) {
        self.scissor = Seen::Read(Scissor { rect: entry_scissor(entry), writer: Writer::ClipPush });
        self.clip_depth = Seen::Read(depth_after);
    }

    fn set_clip_pop(&mut self, depth_after: u32, entry: [u32; 4]) {
        self.scissor = Seen::Read(Scissor { rect: entry_scissor(entry), writer: Writer::ClipPop });
        self.clip_depth = Seen::Read(depth_after);
    }

    fn clip_lost(&mut self, why: &'static str) {
        self.scissor = Seen::Bad(why);
        self.clip_depth = Seen::Bad(why);
    }

    /// Every clear request since the encoder generation began, oldest first.
    /// `None` when more than the ring holds were requested.
    #[allow(dead_code)]
    pub(in crate::gpu::native_pass) fn clears(&self) -> Option<&[ClearEvent]> {
        (!self.clears.overflowed()).then(|| &self.clears.events[..usize::from(self.clears.total)])
    }

    /// The effective-aspect mask of the `index`th clear, see `aspects`.
    #[allow(dead_code)]
    pub(in crate::gpu::native_pass) fn clear_aspects(&self, index: usize) -> Option<u32> {
        let guard = self.clears.guards.get(index).filter(|guard| guard.known)?;
        let event = self.clears.events.get(index).filter(|_| index < usize::from(self.clears.total))?;
        Some(aspects(event, guard))
    }
}

fn low15(rect: [u32; 4]) -> [u32; 4] {
    rect.map(|v| v & LOW15)
}

/// A clip entry is `x0, x1, y0, y1`; the scissor is `x0, y0, x1, y1` in 15 bits.
fn entry_scissor(entry: [u32; 4]) -> [u32; 4] {
    low15([entry[0], entry[2], entry[1], entry[3]])
}

/// The title's unsigned intersection: max of the low edges, min of the high.
fn intersect(top: [u32; 4], pushed: [u32; 4]) -> [u32; 4] {
    [top[0].max(pushed[0]), top[1].min(pushed[1]), top[2].max(pushed[2]), top[3].min(pushed[3])]
}

fn clip_depth(begin: u64, end: u64) -> Result<u32, &'static str> {
    match end.checked_sub(begin) {
        Some(bytes) if bytes % 16 == 0 && bytes / 16 <= MAX_CLIP_DEPTH => Ok((bytes / 16) as u32),
        _ => Err("clip_stack_shape"),
    }
}

/// The `+0x250` extent word as `+913f10` unpacks it. The pass reader checks
/// the bound depth owner's rendering area against it.
pub(super) fn alternate_extent(word: u32) -> (u32, u32) {
    ((word & 0x3fff) + 1, ((word >> 16) & 0x3fff) + 1)
}

fn depth_request(event: &ClearEvent) -> f32 {
    if event.flags & 2 != 0 { f32::from_bits(event.depth_bits) } else { -1.0 }
}

fn depth_cleared(event: &ClearEvent, guard: &Guard) -> bool {
    guard.depth_bound && depth_request(event) >= 0.0
}

fn stencil_cleared(event: &ClearEvent, guard: &Guard) -> bool {
    guard.depth_bound && event.flags & 4 != 0 && (event.stencil as i32) >= 0
}

fn color_cleared(event: &ClearEvent, guard: &Guard) -> bool {
    event.flags & 1 != 0 && guard.color_slots != 0
}

/// Bit 0 color, bit 1 depth, bit 2 stencil, bits 8..15 the non-null color slots.
fn aspects(event: &ClearEvent, guard: &Guard) -> u32 {
    u32::from(color_cleared(event, guard))
        | u32::from(depth_cleared(event, guard)) << 1
        | u32::from(stencil_cleared(event, guard)) << 2
        | u32::from(guard.color_slots) << 8
}

/// The value the title hands on, `1.0 - depth`.
fn title_depth_bits(event: &ClearEvent) -> u32 {
    (1.0 - depth_request(event)).to_bits()
}

/// The stencil dword the title forms: the argument when requested, else `-1`.
fn title_stencil(event: &ClearEvent) -> u32 {
    if event.flags & 4 != 0 { event.stencil } else { u32::MAX }
}

fn at(base: u64, offset: u64) -> Option<u64> {
    base.checked_add(offset)
}

fn qword(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn dword(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}

fn reg32(args: &HookArgs<'_>, index: usize) -> u32 {
    args.gpr(index) as u32
}

fn missed() -> CaptureFailure {
    CaptureFailure::from(Loss::Mapping)
}

// Cost per hit is in the order's report: one gate load, the reads named at each
// handler, and one ordered update through `Capture::apply` (it reads the
// command object `[E]` once and takes one bounded mailbox).

/// `+911e70`: no title memory read. One ordered update.
fn viewport_set(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let rect = [reg32(args, RSI) as i32, reg32(args, RDX) as i32, reg32(args, RCX) as i32, reg32(args, R8) as i32];
    capture.apply(args.gpr(RDI), |state, _| state.set_rect_viewport(rect))
}

/// `+912040`: one 8-byte read of the target owner's width and height.
fn target_bounds(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let dims = at(args.gpr(RSI), 0x264).and_then(|address| capture.read::<8>(address));
    capture.apply(args.gpr(RDI), |state, _| {
        state.target = match dims {
            Some(bytes) => Seen::Read((dword(&bytes, 0), dword(&bytes, 1))),
            None => Seen::Bad("target_owner_unreadable"),
        };
    })
}

/// `+913f10`: one 1-byte guard read. A declined hit does nothing more. Taken:
/// one 4-byte read and one ordered update.
fn alternate_viewport(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let owner = args.gpr(RSI);
    let guard = at(owner, 0x1e3).and_then(|address| capture.read::<1>(address));
    let Some([flags]) = guard else {
        return capture.apply(args.gpr(RDI), |state, _| state.viewport = Seen::Bad("alternate_owner_unreadable"));
    };
    if flags & 0x20 == 0 {
        return Ok(());
    }
    let word = at(owner, 0x250).and_then(|address| capture.read::<4>(address));
    capture.apply(args.gpr(RDI), |state, _| match word {
        Some(bytes) => {
            let (width, height) = alternate_extent(u32::from_le_bytes(bytes));
            state.set_alternate_viewport(width, height);
        }
        None => state.viewport = Seen::Bad("alternate_owner_unreadable"),
    })
}

/// `+992fdf`: one 16-byte read of the override rectangle. `E` is `R15`.
fn scissor_override(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let entry = at(args.gpr(RAX), 0x3c).and_then(|address| capture.read::<16>(address));
    capture.apply(args.gpr(R15), |state, _| match entry {
        Some(bytes) => state.set_override([dword(&bytes, 0), dword(&bytes, 1), dword(&bytes, 2), dword(&bytes, 3)]),
        None => state.scissor = Seen::Bad("override_object_unreadable"),
    })
}

/// The clip stack of `owner`: its depth and the entry `skip` below the top.
fn read_clip(capture: &Capture<State>, owner: u64, skip: u32) -> Result<(u32, Option<[u32; 4]>), &'static str> {
    const UNREADABLE: &str = "clip_stack_unreadable";
    let bounds = at(owner, 0x1e8).and_then(|address| capture.read::<16>(address)).ok_or(UNREADABLE)?;
    let end = qword(&bounds[8..]);
    let depth = clip_depth(qword(&bounds), end)?;
    if depth <= skip {
        return Ok((depth, None));
    }
    let entry = end.checked_sub(16 * u64::from(skip + 1)).and_then(|address| capture.read::<16>(address)).ok_or(UNREADABLE)?;
    Ok((depth, Some([dword(&entry, 0), dword(&entry, 1), dword(&entry, 2), dword(&entry, 3)])))
}

fn holder_encoder(capture: &Capture<State>, holder: u64) -> Result<u64, CaptureFailure> {
    capture.read::<8>(holder).map(u64::from_le_bytes).filter(|&encoder| encoder != 0).ok_or_else(missed)
}

/// `+ddb750`: reads the holder qword, the stack bounds and the top entry.
fn clip_push(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let encoder = holder_encoder(capture, args.gpr(R9))?;
    let pushed = [reg32(args, RSI), reg32(args, RCX), reg32(args, RDX), reg32(args, R8)];
    let stack = read_clip(capture, args.gpr(RDI), 0);
    capture.apply(encoder, |state, _| match stack {
        Ok((depth, top)) => state.set_clip_push(depth + 1, top.map_or(pushed, |top| intersect(top, pushed))),
        Err(why) => state.clip_lost(why),
    })
}

/// `+ddb990`: reads the holder qword, the stack bounds and the entry below the top.
fn clip_pop(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let encoder = holder_encoder(capture, args.gpr(RSI))?;
    let stack = read_clip(capture, args.gpr(RDI), 1);
    capture.apply(encoder, |state, _| match stack {
        Ok((0, _)) => state.clip_lost("clip_stack_underflow"),
        Ok((depth, below)) => state.set_clip_pop(depth - 1, below.unwrap_or(EMPTY_CLIP)),
        Err(why) => state.clip_lost(why),
    })
}

pub(super) fn spot_depth_bound(encoder: u64) -> Option<bool> {
    let mut bytes = [0; 8];
    crate::mem::copy_checked_diagnostic(at(encoder, 0xa0)?, &mut bytes,
        crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire))?;
    Some(u64::from_le_bytes(bytes) != 0)
}

fn lane(vector: [u8; 16], index: usize) -> u32 {
    dword(&vector, index)
}

pub(super) fn spot_request(args: &HookArgs<'_>) -> Option<super::super::packet::spot::ClearRequest> {
    Some(super::super::packet::spot::ClearRequest {
        encoder: args.gpr(RDI),
        flags: reg32(args, RSI),
        depth_bits: lane(args.xmm(2)?, 0),
        stencil: reg32(args, RDX),
    })
}

/// `+9133f0`: up to one 64-byte read (color slots, only with the color bit) and
/// one 8-byte read (bound depth owner, only with a depth or stencil bit), then
/// one ordered update that appends the request.
fn clear_request(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let (Some(color), Some(extra), Some(depth)) = (args.xmm(0), args.xmm(1), args.xmm(2)) else {
        return Err(CaptureFailure::for_encoder(Loss::MissedObservation, args.gpr(RDI)));
    };
    let encoder = args.gpr(RDI);
    let flags = reg32(args, RSI);
    let stencil = reg32(args, RDX);
    let mut guard = Guard { known: true, ..Guard::default() };
    if flags & 1 != 0 {
        match at(encoder, 0x20).and_then(|address| capture.read::<64>(address)) {
            Some(slots) => {
                guard.color_slots = (0..8).fold(0, |mask, i| mask | u8::from(qword(&slots[i * 8..]) != 0) << i);
            }
            None => guard.known = false,
        }
    }
    if flags & 6 != 0 {
        match at(encoder, 0xa0).and_then(|address| capture.read::<8>(address)) {
            Some(owner) => guard.depth_bound = qword(&owner) != 0,
            None => guard.known = false,
        }
    }
    let color_bits = [lane(color, 0), lane(extra, 0), lane(color, 1), lane(extra, 1)];
    let depth_bits = lane(depth, 0);
    capture.apply(encoder, |state, sequence| {
        state.clears.push(ClearEvent { sequence, flags, color_bits, depth_bits, stencil }, guard);
    })
}

const fn site(rva: u64, len: usize, hash: u64, xmm: u8, handler: fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>) -> ReaderSite<State> {
    ReaderSite {
        code: Fingerprint { rva, len, hash },
        abi: Abi { xmm, prologue_stack_bytes: 0 },
        handler,
    }
}

// Displaced bytes are whole instructions: `push rbp; mov rbp,rsp; push r15`
// (or `push r14` at +ddb990) for the six-byte entries and
// `mov edi,[rax+0x3c]; mov edx,0x7fff` for +992fdf.
pub(super) static SITES: [ReaderSite<State>; 7] = [
    site(0x912040, 6, 0x82d75a35aabe38aa, 0, target_bounds),
    site(0x911e70, 6, 0x82d75a35aabe38aa, 0, viewport_set),
    site(0x913f10, 6, 0x82d75a35aabe38aa, 0, alternate_viewport),
    site(0x992fdf, 8, 0x4ef6f3d2fe221252, 0, scissor_override),
    site(0xddb750, 6, 0x82d75a35aabe38aa, 0, clip_push),
    site(0xddb990, 6, 0x82d75b35aabe3a5d, 0, clip_pop),
    site(0x9133f0, 6, 0x82d75a35aabe38aa, 0b111, clear_request),
];

// No site tells a caller apart: the values come from each call's own arguments.
pub(super) const CALLERS: &[Fingerprint] = &[];

// The group uses statically initialized storage.
pub(super) fn install() {}

pub(super) fn capture(
    site: &ReaderSite<State>, args: &HookArgs<'_>, capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

const fn leaf(name: &'static str, slot: Option<u8>, next_rva: u32, lower: LowerLeaf) -> Field {
    Field { name, source: Source::Title, slot, face: None, next_rva, lower, resolve: None }
}

const VIEWPORT: u32 = 0x911e70;
const SCISSOR: u32 = 0x911f72;
const CLEAR: u32 = 0x9133f0;

pub(super) const FIELDS: &[Field] = &[
    leaf("dynamic.state.viewport.x0", None, VIEWPORT, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.y0", None, VIEWPORT, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.x1", None, VIEWPORT, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.y1", None, VIEWPORT, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.z_scale", None, VIEWPORT, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.z_offset", None, VIEWPORT, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.count", None, VIEWPORT, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.orientation", None, 0x1d1f480, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.viewport.target_extent", None, 0x912040, NO_VIEWPORT_LOWER),
    leaf("dynamic.state.scissor.x0", None, SCISSOR, NO_SCISSOR_LOWER),
    leaf("dynamic.state.scissor.y0", None, SCISSOR, NO_SCISSOR_LOWER),
    leaf("dynamic.state.scissor.x1", None, SCISSOR, NO_SCISSOR_LOWER),
    leaf("dynamic.state.scissor.y1", None, SCISSOR, NO_SCISSOR_LOWER),
    leaf("dynamic.state.scissor.writer", None, SCISSOR, NO_SCISSOR_LOWER),
    leaf("dynamic.state.scissor.count", None, SCISSOR, NO_SCISSOR_LOWER),
    leaf("dynamic.state.scissor.clip_depth", None, 0xddb750, NO_SCISSOR_LOWER),
    leaf("dynamic.state.draw_rect", None, SCISSOR, NO_SCISSOR_LOWER),
    leaf("pass.clear.count", None, CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.flags", None, CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.aspects", None, CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.depth", None, CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.stencil", None, CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.color", Some(0), CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.color", Some(1), CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.color", Some(2), CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.last.color", Some(3), CLEAR, NO_CLEAR_LOWER),
    leaf("pass.clear.load_action", None, CLEAR, NO_CLEAR_LOWER),
];

fn unreadable(reason: &'static str, next_rva: u32) -> FieldState<Value> {
    FieldState::Unreadable(TraceId { reason, next_rva })
}

/// The leaf values for one member. `complete` is true when the encoder
/// generation was observed from its start, so a count of zero is known.
fn read_leaf(field: &Field, state: &State, complete: bool) -> FieldState<Value> {
    let rect = |i: usize| state.viewport.leaf(field, move |v| Value::I32(v.rect[i]));
    let edge = |i: usize| state.scissor.leaf(field, move |s| Value::U32(s.rect[i]));
    match (field.name, field.slot) {
        ("dynamic.state.viewport.x0", _) => rect(0),
        ("dynamic.state.viewport.y0", _) => rect(1),
        ("dynamic.state.viewport.x1", _) => rect(2),
        ("dynamic.state.viewport.y1", _) => rect(3),
        ("dynamic.state.viewport.z_scale", _) => state.viewport.leaf(field, |v| Value::FloatBits(v.z[0])),
        ("dynamic.state.viewport.z_offset", _) => state.viewport.leaf(field, |v| Value::FloatBits(v.z[1])),
        ("dynamic.state.viewport.count", _) => state.viewport.leaf(field, |_| Value::U32(1)),
        // The helper at +1d1f480 forms the signed Y scale into a stack buffer
        // after it returns; an entry observation cannot see it.
        ("dynamic.state.viewport.orientation", _) => unreadable("viewport_helper_output_unobserved", field.next_rva),
        ("dynamic.state.viewport.target_extent", _) => state.target.leaf(field, |(w, h)| Value::Extent(w, h)),
        ("dynamic.state.scissor.x0", _) => edge(0),
        ("dynamic.state.scissor.y0", _) => edge(1),
        ("dynamic.state.scissor.x1", _) => edge(2),
        ("dynamic.state.scissor.y1", _) => edge(3),
        ("dynamic.state.scissor.writer", _) => state.scissor.leaf(field, |s| Value::U32(s.writer as u32)),
        ("dynamic.state.scissor.count", _) => state.scissor.leaf(field, |_| Value::U32(1)),
        ("dynamic.state.scissor.clip_depth", _) => state.clip_depth.leaf(field, Value::U32),
        // The intersection of viewport, scissor, window and generic scissors is
        // not proved for any draw yet.
        ("dynamic.state.draw_rect", _) => unreadable("final_intersection_unproved", field.next_rva),
        ("pass.clear.count", _) if complete && !state.clears.overflowed() => {
            FieldState::Read(Value::U32(u32::from(state.clears.total)))
        }
        ("pass.clear.count", _) if complete => unreadable("clear_ring_capacity", field.next_rva),
        ("pass.clear.count", _) => unreadable("unknown_since_enable", field.next_rva),
        ("pass.clear.load_action", _) => unreadable("clear_request_not_load_action", field.next_rva),
        _ => read_last_clear(field, state),
    }
}

fn read_last_clear(field: &Field, state: &State) -> FieldState<Value> {
    if state.clears.overflowed() {
        return unreadable("clear_ring_capacity", field.next_rva);
    }
    let Some(last) = state.clears.last() else {
        return FieldState::Unseen;
    };
    let (event, guard) = (&state.clears.events[last], &state.clears.guards[last]);
    let lane = |i: usize| FieldState::Read(Value::FloatBits(event.color_bits[i]));
    match (field.name, field.slot) {
        ("pass.clear.last.flags", _) => FieldState::Read(Value::U32(event.flags)),
        ("pass.clear.last.depth", _) => FieldState::Read(Value::FloatBits(title_depth_bits(event))),
        ("pass.clear.last.stencil", _) => FieldState::Read(Value::U32(title_stencil(event) & 0xff)),
        ("pass.clear.last.color", Some(i)) if i < 4 => lane(usize::from(i)),
        ("pass.clear.last.aspects", _) if guard.known => FieldState::Read(Value::U32(aspects(event, guard))),
        ("pass.clear.last.aspects", _) => unreadable("clear_guard_unreadable", field.next_rva),
        _ => unreadable("unknown_view_clear_leaf", field.next_rva),
    }
}

pub(super) fn project(field: &Field, state: Option<&State>, member: &FrozenMember<'_>) -> FieldState<Value> {
    match state {
        Some(state) => read_leaf(field, state, member.state.unset == NO_SETTER),
        None => FieldState::Unseen,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::titlefix::fnv1a;

    fn leaf_of(state: &State, name: &str, slot: Option<u8>) -> FieldState<Value> {
        let field = FIELDS.iter().find(|f| f.name == name && f.slot == slot).expect("field");
        read_leaf(field, state, true)
    }

    fn read(state: &State, name: &str) -> Value {
        match leaf_of(state, name, None) {
            FieldState::Read(value) => value,
            other => panic!("{name}: {other:?}"),
        }
    }

    fn reason(state: &State, name: &str, slot: Option<u8>) -> &'static str {
        match leaf_of(state, name, slot) {
            FieldState::Unreadable(trace) => trace.reason,
            other => panic!("{name}: {other:?}"),
        }
    }

    fn scissor_of(state: &State) -> [u32; 4] {
        match state.scissor {
            Seen::Read(s) => s.rect,
            other => panic!("{other:?}"),
        }
    }

    fn writer_of(state: &State) -> Writer {
        match state.scissor {
            Seen::Read(s) => s.writer,
            other => panic!("{other:?}"),
        }
    }

    fn clear(sequence: u64, flags: u32) -> ClearEvent {
        ClearEvent {
            sequence, flags, color_bits: [1, 2, 3, 4], depth_bits: 1.0f32.to_bits(), stencil: 0,
        }
    }

    const BOUND: Guard = Guard { known: true, color_slots: 0b101, depth_bound: true };

    #[test]
    fn site_hashes_match_the_displaced_bytes() {
        let prologue = [0x55, 0x48, 0x89, 0xe5, 0x41, 0x57];
        let pop = [0x55, 0x48, 0x89, 0xe5, 0x41, 0x56];
        let override_bytes = [0x8b, 0x78, 0x3c, 0xba, 0xff, 0x7f, 0x00, 0x00];
        for site in &SITES {
            let bytes: &[u8] = match site.code.rva {
                0xddb990 => &pop,
                0x992fdf => &override_bytes,
                _ => &prologue,
            };
            assert_eq!(bytes.len(), site.code.len, "{:#x}", site.code.rva);
            assert_eq!(fnv1a(bytes), site.code.hash, "{:#x}", site.code.rva);
        }
    }

    #[test]
    fn sites_are_distinct_and_only_the_clear_takes_vectors() {
        for (i, a) in SITES.iter().enumerate() {
            for b in &SITES[..i] {
                assert!(a.code.rva + a.code.len as u64 <= b.code.rva || b.code.rva + b.code.len as u64 <= a.code.rva);
            }
            assert_eq!(a.abi.xmm, if a.code.rva == 0x9133f0 { 0b111 } else { 0 });
            assert_eq!(a.abi.prologue_stack_bytes, 0);
        }
    }

    #[test]
    fn fields_are_unique_and_their_lower_leaves_are_named_gaps() {
        for (i, a) in FIELDS.iter().enumerate() {
            assert!(FIELDS[..i].iter().all(|b| (a.name, a.slot) != (b.name, b.slot)), "{}", a.name);
            assert!(matches!(a.lower, LowerLeaf::Missing(_)));
        }
    }

    #[test]
    fn a_viewport_cache_hit_still_rewrites_the_local_scissor() {
        let mut state = State::default();
        state.set_rect_viewport([0, 0, 1024, 512]);
        // An override rectangle takes the scissor while the viewport stays.
        state.set_override([8, 100, 16, 200]);
        assert_eq!(writer_of(&state), Writer::Override);
        assert_eq!(scissor_of(&state), [8, 16, 100, 200]);
        assert_eq!(read(&state, "dynamic.state.viewport.x1"), Value::I32(1024));
        // The same endpoints again: the title's viewport compare hits, its
        // scissor compare does not, and the local scissor returns.
        state.set_rect_viewport([0, 0, 1024, 512]);
        assert_eq!(writer_of(&state), Writer::Local);
        assert_eq!(scissor_of(&state), [0, 0, 1024, 512]);
        assert_eq!(read(&state, "dynamic.state.scissor.writer"), Value::U32(1));
    }

    #[test]
    fn the_local_scissor_keeps_fifteen_bits_and_the_viewport_keeps_all_of_them() {
        let mut state = State::default();
        state.set_rect_viewport([-1, 0x8001, 0x1_0000 - 1, 0x7fff]);
        assert_eq!(read(&state, "dynamic.state.viewport.x0"), Value::I32(-1));
        assert_eq!(read(&state, "dynamic.state.viewport.y0"), Value::I32(0x8001));
        assert_eq!(scissor_of(&state), [0x7fff, 1, 0x7fff, 0x7fff]);
    }

    #[test]
    fn alternate_z_replaces_and_is_replaced() {
        let mut state = State::default();
        assert!(matches!(leaf_of(&state, "dynamic.state.viewport.z_scale", None), FieldState::Unseen));
        state.set_rect_viewport([0, 0, 64, 64]);
        assert_eq!(read(&state, "dynamic.state.viewport.z_scale"), Value::FloatBits(1.0f32.to_bits()));
        assert_eq!(read(&state, "dynamic.state.viewport.z_offset"), Value::FloatBits(0));
        let local = scissor_of(&state);
        state.set_alternate_viewport(256, 128);
        assert_eq!(read(&state, "dynamic.state.viewport.z_scale"), Value::FloatBits(0.5f32.to_bits()));
        assert_eq!(read(&state, "dynamic.state.viewport.z_offset"), Value::FloatBits(0.5f32.to_bits()));
        assert_eq!(read(&state, "dynamic.state.viewport.x1"), Value::I32(256));
        assert_eq!(read(&state, "dynamic.state.viewport.y1"), Value::I32(128));
        assert_eq!(scissor_of(&state), local, "the alternate path leaves the scissor alone");
        state.set_rect_viewport([0, 0, 64, 64]);
        assert_eq!(read(&state, "dynamic.state.viewport.z_scale"), Value::FloatBits(1.0f32.to_bits()));
    }

    #[test]
    fn alternate_extent_decodes_fourteen_bit_fields() {
        assert_eq!(alternate_extent(0), (1, 1));
        assert_eq!(alternate_extent(0x01ff_07ff), (0x7ff + 1, 0x1ff + 1));
        assert_eq!(alternate_extent(0xffff_ffff), (0x4000, 0x4000));
    }

    #[test]
    fn nested_clips_intersect_and_pop_back() {
        let mut state = State::default();
        let mut stack: Vec<[u32; 4]> = Vec::new();
        let mut push = |state: &mut State, pushed: [u32; 4]| {
            let clipped = stack.last().map_or(pushed, |top| intersect(*top, pushed));
            stack.push(clipped);
            state.set_clip_push(stack.len() as u32, clipped);
        };
        push(&mut state, [10, 500, 20, 400]);
        assert_eq!(scissor_of(&state), [10, 20, 500, 400]);
        push(&mut state, [0, 300, 50, 900]);
        assert_eq!(scissor_of(&state), [10, 50, 300, 400]);
        assert_eq!(read(&state, "dynamic.state.scissor.clip_depth"), Value::U32(2));
        assert_eq!(writer_of(&state), Writer::ClipPush);
        // Pop restores the entry below the top, then the full-range rectangle.
        state.set_clip_pop(1, [10, 500, 20, 400]);
        assert_eq!(scissor_of(&state), [10, 20, 500, 400]);
        state.set_clip_pop(0, EMPTY_CLIP);
        assert_eq!(scissor_of(&state), [0, 0, 0x4000, 0x4000]);
        assert_eq!(writer_of(&state), Writer::ClipPop);
        assert_eq!(read(&state, "dynamic.state.scissor.clip_depth"), Value::U32(0));
    }

    #[test]
    fn a_disjoint_push_keeps_the_title_ordering_of_the_edges() {
        // The title does not normalise: low edge above high edge stays so.
        assert_eq!(intersect([100, 200, 100, 200], [300, 400, 0, 50]), [300, 200, 100, 50]);
        assert_eq!(entry_scissor([300, 200, 100, 50]), [300, 100, 200, 50]);
    }

    #[test]
    fn clip_stack_shape_is_checked() {
        assert_eq!(clip_depth(0x1000, 0x1000), Ok(0));
        assert_eq!(clip_depth(0x1000, 0x1030), Ok(3));
        assert_eq!(clip_depth(0x1000, 0x1008), Err("clip_stack_shape"));
        assert_eq!(clip_depth(0x1000, 0xff0), Err("clip_stack_shape"));
        assert_eq!(clip_depth(0, 16 * (MAX_CLIP_DEPTH + 1)), Err("clip_stack_shape"));
        let mut state = State::default();
        state.set_rect_viewport([0, 0, 8, 8]);
        state.clip_lost("clip_stack_unreadable");
        assert_eq!(reason(&state, "dynamic.state.scissor.x0", None), "clip_stack_unreadable");
        assert_eq!(reason(&state, "dynamic.state.scissor.clip_depth", None), "clip_stack_unreadable");
        assert!(matches!(leaf_of(&state, "dynamic.state.viewport.x0", None), FieldState::Read(_)));
    }

    #[test]
    fn two_identical_clears_around_a_draw_stay_two_ordered_events() {
        let mut state = State::default();
        state.clears.push(clear(10, 2), BOUND);
        let first_member = state;
        state.clears.push(clear(30, 2), BOUND);
        let second_member = state;
        // The frozen member that saw one clear does not change.
        assert_eq!(first_member.clears().unwrap().len(), 1);
        assert_eq!(read(&first_member, "pass.clear.count"), Value::U32(1));
        let both = second_member.clears().unwrap();
        assert_eq!(both.len(), 2);
        assert!(both[0].sequence < both[1].sequence);
        assert_eq!(ClearEvent { sequence: 0, ..both[0] }, ClearEvent { sequence: 0, ..both[1] });
        assert_eq!(read(&second_member, "pass.clear.count"), Value::U32(2));
        assert_ne!(first_member, second_member);
    }

    #[test]
    fn clear_aspects_follow_the_title_guards() {
        let depth_only = clear(1, 2);
        assert_eq!(aspects(&depth_only, &BOUND), 0b10 | 0b101 << 8);
        // No bound depth owner: the title skips depth and stencil.
        let unbound = Guard { depth_bound: false, ..BOUND };
        assert_eq!(aspects(&depth_only, &unbound), 0b101 << 8);
        // A negative depth or a NaN does not clear depth.
        let negative = ClearEvent { depth_bits: (-0.5f32).to_bits(), ..depth_only };
        let nan = ClearEvent { depth_bits: f32::NAN.to_bits(), ..depth_only };
        assert_eq!(aspects(&negative, &BOUND) & 0b110, 0);
        assert_eq!(aspects(&nan, &BOUND) & 0b110, 0);
        // A depth request without its flag is the title's -1.0.
        let no_flag = ClearEvent { flags: 4, stencil: 7, ..depth_only };
        assert_eq!(aspects(&no_flag, &BOUND) & 0b110, 0b100);
        // A stencil argument with its sign bit set is no stencil clear.
        let signed = ClearEvent { flags: 4, stencil: 0x8000_0001, ..depth_only };
        assert_eq!(aspects(&signed, &BOUND) & 0b110, 0);
        // Color needs the bit and at least one non-null slot.
        let color = clear(1, 1);
        assert_eq!(aspects(&color, &BOUND) & 1, 1);
        assert_eq!(aspects(&color, &Guard { color_slots: 0, ..BOUND }) & 1, 0);
        assert_eq!(aspects(&clear(1, 4), &Guard { color_slots: 0, ..BOUND }) & 1, 0);
    }

    #[test]
    fn the_title_depth_conversion_and_stencil_dword_are_kept() {
        let mut state = State::default();
        let event = ClearEvent { depth_bits: 0.25f32.to_bits(), stencil: 0x1ff, ..clear(5, 6) };
        state.clears.push(event, BOUND);
        assert_eq!(read(&state, "pass.clear.last.depth"), Value::FloatBits(0.75f32.to_bits()));
        assert_eq!(read(&state, "pass.clear.last.stencil"), Value::U32(0xff));
        assert_eq!(read(&state, "pass.clear.last.flags"), Value::U32(6));
        // The request the spot and cascade passes make: flags 2, depth 1.0.
        let mut spot = State::default();
        spot.clears.push(clear(9, 2), BOUND);
        assert_eq!(read(&spot, "pass.clear.last.depth"), Value::FloatBits(0));
        assert_eq!(read(&spot, "pass.clear.last.stencil"), Value::U32(0xff));
        assert_eq!(read(&spot, "pass.clear.last.aspects"), Value::U32(0b10 | 0b101 << 8));
        assert!(matches!(leaf_of(&spot, "pass.clear.last.color", Some(3)), FieldState::Read(Value::FloatBits(4))));
    }

    #[test]
    fn clear_leaves_name_their_gaps() {
        let mut state = State::default();
        state.set_rect_viewport([0, 0, 1, 1]);
        // No clear yet: unseen, not zero-filled. The count is known to be zero.
        assert!(matches!(leaf_of(&state, "pass.clear.last.flags", None), FieldState::Unseen));
        assert_eq!(read(&state, "pass.clear.count"), Value::U32(0));
        // A generation that began before capture cannot claim a count.
        let field = FIELDS.iter().find(|f| f.name == "pass.clear.count").unwrap();
        assert!(matches!(read_leaf(field, &state, false), FieldState::Unreadable(t) if t.reason == "unknown_since_enable"));
        assert_eq!(reason(&state, "pass.clear.load_action", None), "clear_request_not_load_action");
        assert_eq!(reason(&state, "dynamic.state.draw_rect", None), "final_intersection_unproved");
        assert_eq!(reason(&state, "dynamic.state.viewport.orientation", None), "viewport_helper_output_unobserved");
        // An unknown guard read leaves the aspects unreadable but keeps the request.
        state.clears.push(clear(2, 3), Guard { known: false, ..BOUND });
        assert_eq!(reason(&state, "pass.clear.last.aspects", None), "clear_guard_unreadable");
        assert_eq!(read(&state, "pass.clear.last.flags"), Value::U32(3));
        assert_eq!(state.clear_aspects(0), None);
    }

    #[test]
    fn more_clears_than_the_ring_holds_are_named_not_dropped_silently() {
        let mut state = State::default();
        for i in 0..=RING as u64 {
            state.clears.push(clear(i + 1, 2), BOUND);
        }
        assert!(state.clears().is_none());
        assert_eq!(reason(&state, "pass.clear.count", None), "clear_ring_capacity");
        assert_eq!(reason(&state, "pass.clear.last.flags", None), "clear_ring_capacity");
        let mut full = State::default();
        for i in 0..RING as u64 {
            full.clears.push(clear(i + 1, 2), BOUND);
        }
        assert_eq!(full.clears().unwrap().len(), RING);
        assert_eq!(full.clear_aspects(RING - 1), Some(0b10 | 0b101 << 8));
        assert_eq!(full.clear_aspects(RING), None);
    }

    #[test]
    fn a_failed_owner_read_is_named_and_does_not_hide_other_leaves() {
        let mut state = State::default();
        state.set_rect_viewport([0, 0, 32, 32]);
        state.target = Seen::Bad("target_owner_unreadable");
        assert_eq!(reason(&state, "dynamic.state.viewport.target_extent", None), "target_owner_unreadable");
        assert!(matches!(leaf_of(&state, "dynamic.state.viewport.y1", None), FieldState::Read(Value::I32(32))));
        state.target = Seen::Read((32, 32));
        assert_eq!(read(&state, "dynamic.state.viewport.target_extent"), Value::Extent(32, 32));
        state.viewport = Seen::Bad("alternate_owner_unreadable");
        assert_eq!(reason(&state, "dynamic.state.viewport.z_scale", None), "alternate_owner_unreadable");
    }
}
