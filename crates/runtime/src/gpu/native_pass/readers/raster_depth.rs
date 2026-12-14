//! Raster and depth reader group (B2). Level 1 only: it records what the
//! title requested on each encoder and the constructor inputs behind it.
//!
//! Sources, all class 1 (title arguments, title objects read at the call):
//! - raster constructor `+902357`: mode `ESI`, cull `EDX`, bias floats `XMM0/XMM1`;
//! - raster setter `+911900`: encoder `RDI`, preset `RSI`, the two floats
//!   at preset `+8/+0xc` (independent of the prepared first qword);
//! - depth/stencil constructor `+90245b`: output `RDI`, `EDX/ECX/R8D/R9D`
//!   and eight entry stack arguments;
//! - depth/stencil setter `+911ab0`: `DL` is both references;
//! - stencil override `+a579f0`: `SIL` replaces both references.
//!
//! The prepared qwords of a preset are class 3. They are never read here.
//! A setter joins its preset to the constructor receipt without them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::game::TraceId;
use super::super::span::Mailbox;
use super::sites::{self, Abi, Fingerprint, HookArgs, REGISTRATION_GENERATION};
use super::state::{self, Loss};
use super::types::{
    Capture, CaptureFailure, Face, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value,
};

type Joined<T> = Result<T, &'static str>;

const NO_LOWER_LEAF: &str = "no_lower_raster_depth_leaf";
const FALLBACK_PRESET: &str = "fallback_preset_unjoined";
const NOT_SEEN: &str = "constructor_not_seen_since_enable";
const AMBIGUOUS: &str = "ambiguous_constructor_receipts";
const OUTPUT_COPIED: &str = "constructor_output_copied_before_apply";
const ASPECTS_OWNER: &str = "active_aspects_owned_by_pass_group";

// ------------------------------------------------------------------ state

/// The raster preset the encoder last applied, with its joined recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Raster {
    /// Float bits at preset `+8` and `+0xc`, read at the setter, sign kept.
    bias: [u32; 2],
    recipe: Joined<RasterCtor>,
}

/// One raster constructor call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RasterCtor {
    mode: u32,
    cull: u32,
    /// The input floats equal a scene float pair captured this window.
    scene: bool,
}

/// One depth/stencil constructor call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DepthCtor {
    select: [u32; 4],
    stack: [u32; 8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Refs {
    front: u8,
    back: u8,
}

/// Small and `Copy`. It holds no counters, so a repeated identical setter
/// makes no new version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct State {
    raster: Option<Raster>,
    depth: Option<Joined<DepthCtor>>,
    refs: Option<Refs>,
}

super::state::version_fields!(
    raster: Option<Raster>,
    depth: Option<Joined<DepthCtor>>,
    refs: Option<Refs>,
);

fn raster_applied(state: &mut State, bias: [u32; 2], recipe: Joined<RasterCtor>) {
    state.raster = Some(Raster { bias, recipe });
}

/// `+911ab0` sets both references from `DL` and a preset. `+a579f0` replaces
/// only the references and leaves the preset, and so its masks, alone.
fn depth_applied(state: &mut State, preset: Joined<DepthCtor>, reference: u8) {
    state.depth = Some(preset);
    state.refs = Some(Refs { front: reference, back: reference });
}

fn reference_overridden(state: &mut State, reference: u8) {
    state.refs = Some(Refs { front: reference, back: reference });
}

// -------------------------------------------------------- receipt tables

const SHARDS: usize = 64;
const WAYS: usize = 4;
pub(super) const REGISTRATION_CAPACITY: usize = SHARDS * WAYS;

#[derive(Clone, Copy)]
struct DepthReceipt {
    ctor: DepthCtor,
    mapping: u64,
    window: u64,
}

#[derive(Clone, Copy)]
struct Entry<T> {
    key: u64,
    epoch: u64,
    value: T,
}

struct Shard<T> {
    entries: Mailbox<[Option<Entry<T>>; WAYS]>,
    lost_epoch: AtomicU64,
    occupied: AtomicU64,
}

struct Table<T: Copy + Send + 'static> {
    shards: Box<[Shard<T>]>,
}

impl<T: Copy + Send + 'static> Table<T> {
    fn new() -> Self {
        Self {
            shards: (0..SHARDS).map(|_| Shard {
                entries: state::occupied_slot([None; WAYS]),
                lost_epoch: AtomicU64::new(0),
                occupied: AtomicU64::new(0),
            }).collect(),
        }
    }

    fn memory_usage(&self) -> super::super::memory::Usage {
        super::super::memory::Usage::new(
            self.shards.iter().map(|shard| shard.occupied.load(Relaxed) as usize).sum(),
            size_of_val(&*self.shards),
        )
    }

    fn shard(&self, key: u64) -> &Shard<T> {
        let mixed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SHARDS.ilog2());
        &self.shards[mixed as usize]
    }

    fn insert(&self, key: u64, epoch: u64, value: T, same: impl Fn(&T, &T) -> bool) -> Result<(), Loss> {
        self.insert_with_stats(key, epoch, value, same, |_| {})
    }

    fn insert_with_stats(
        &self, key: u64, epoch: u64, value: T, same: impl Fn(&T, &T) -> bool,
        inserted: impl FnOnce(bool),
    ) -> Result<(), Loss> {
        let shard = self.shard(key);
        shard.entries.try_update(|ways| {
            let slot = ways.iter()
                .position(|w| w.as_ref().is_some_and(|e| e.key == key && e.epoch == epoch && same(&e.value, &value)))
                .or_else(|| ways.iter().position(|w| w.as_ref().is_none_or(|e| e.epoch < epoch)));
            let Some(slot) = slot else {
                // Losing one candidate could make a later ambiguous join look unique.
                shard.lost_epoch.fetch_max(epoch, Relaxed);
                return Err(Loss::Full);
            };
            if ways[slot].is_none() { shard.occupied.fetch_add(1, Relaxed); }
            inserted(ways[slot].is_none());
            ways[slot] = Some(Entry { key, epoch, value });
            Ok(())
        }).unwrap_or_else(|| {
            shard.lost_epoch.fetch_max(epoch, Relaxed);
            Err(Loss::Busy)
        })
    }

    fn remove(&self, key: u64, epoch: u64, removed: impl FnOnce()) {
        let shard = self.shard(key);
        if shard.entries.try_update(|ways| {
            if let Some(slot) = ways.iter_mut().find(|slot| {
                slot.is_some_and(|entry| entry.key == key && entry.epoch == epoch)
            }) {
                *slot = None;
                shard.occupied.fetch_sub(1, Relaxed);
                removed();
            }
        }).is_none() {
            shard.lost_epoch.fetch_max(epoch, Relaxed);
        }
    }

    fn lookup(&self, key: u64, epoch: u64, mut visit: impl FnMut(&T)) -> Result<(), Loss> {
        let shard = self.shard(key);
        shard.entries.try_update(|ways| {
            if shard.lost_epoch.load(Relaxed) >= epoch {
                return Err(Loss::MissedObservation);
            }
            for entry in ways.iter().flatten() {
                if entry.key == key && entry.epoch == epoch {
                    visit(&entry.value);
                }
            }
            Ok(())
        }).ok_or(Loss::Busy)?
    }
}

struct Tables {
    raster: Table<RasterCtor>,
    depth: Table<DepthReceipt>,
    scene: Table<()>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub(super) fn install() {
    TABLES.get_or_init(|| Tables { raster: Table::new(), depth: Table::new(), scene: Table::new() });
}

pub(super) fn memory_usage() -> (super::super::memory::Usage, super::super::memory::Usage) {
    TABLES.get().map_or_else(Default::default, |tables| (
        [tables.raster.memory_usage(), tables.scene.memory_usage()].into_iter().sum(),
        tables.depth.memory_usage(),
    ))
}

fn tables() -> &'static Tables {
    TABLES.get().expect("raster receipt tables installed")
}

const SIGN: u32 = 0x8000_0000;

/// The raster constructor returns the negated input floats at preset
/// `+8/+0xc`. A setter's floats therefore key back to the constructor inputs.
fn preset_key(preset_floats: [u32; 2]) -> u64 {
    u64::from(preset_floats[0]) << 32 | u64::from(preset_floats[1])
}

fn input_key(x0: u32, x1: u32) -> u64 {
    preset_key([x0 ^ SIGN, x1 ^ SIGN])
}

fn scene_key(a: u32, b: u32) -> u64 {
    preset_key([a.min(b), a.max(b)])
}

fn scene_seen(table: &Table<()>, epoch: u64, a0: u32, a4: u32) -> Result<(), Loss> {
    table.insert(scene_key(a0, a4), epoch, (), |_, _| true)
}

fn raster_constructed(
    tables: &Tables, epoch: u64, mode: u32, cull: u32, x0: u32, x1: u32,
) -> Result<(), Loss> {
    let mut scene = false;
    tables.scene.lookup(scene_key(x0, x1), epoch, |_| scene = true).inspect_err(|_| {
        // This constructor still ran, even though its scene receipt was lost.
        tables.raster.shard(input_key(x0, x1)).lost_epoch.fetch_max(epoch, Relaxed);
    })?;
    tables.raster.insert(input_key(x0, x1), epoch, RasterCtor { mode, cull, scene },
        |a, b| a.mode == b.mode && a.cull == b.cull)
}

/// The encoder's own preset slots: class `k` lives at `E+0x1d8+0x10*k` and
/// the spot and cascade setups build class `k` with cull selector `k`.
fn preset_slot(encoder: u64, preset: u64) -> Option<u32> {
    match preset.wrapping_sub(encoder) {
        0x1d8 => Some(0),
        0x1e8 => Some(1),
        0x1f8 => Some(2),
        _ => None,
    }
}

/// Joins a setter's preset to its constructor receipt by the independent
/// floats, narrowed by the encoder slot when the preset is one of the three.
/// Two different recipes with the same floats and no slot stay ambiguous.
/// Zero floats are the shared fallback preset, built once at renderer init.
fn raster_joined(table: &Table<RasterCtor>, epoch: u64, bias: [u32; 2], slot: Option<u32>) -> Joined<RasterCtor> {
    if (bias[0] << 1 | bias[1] << 1) == 0 {
        return Err(FALLBACK_PRESET);
    }
    let (mut found, mut many) = (None::<RasterCtor>, false);
    table.lookup(preset_key(bias), epoch, |ctor| {
        if slot.is_some_and(|slot| slot != ctor.cull) {
            return;
        }
        match found {
            Some(prior) if prior.mode != ctor.mode || prior.cull != ctor.cull => many = true,
            _ => found = Some(*ctor),
        }
    }).map_err(Loss::name)?;
    if many { Err(AMBIGUOUS) } else { found.ok_or(NOT_SEEN) }
}

/// The constructor writes its result to `RDI`. A setter joins only a preset
/// at that same address. The title copies the result before applying it, so a
/// miss is the expected case until the copy is tapped.
fn depth_joined(table: &Table<DepthReceipt>, epoch: u64, mapping: u64, preset: u64) -> Joined<DepthCtor> {
    let mut found = None;
    table.lookup(preset, REGISTRATION_GENERATION, |entry| found = Some(*entry))
        .inspect_err(|&why| if why == Loss::MissedObservation { sites::registration_stale(); })
        .map_err(Loss::name)?;
    let receipt = found.ok_or(OUTPUT_COPIED)?;
    if receipt.mapping != mapping {
        sites::registration_remap();
        return Err(Loss::Mapping.name());
    }
    // +904d8d and its neighbours construct at rbp-0xca0 and copy to
    // renderer storage. A reused stack address cannot prove a later join.
    if receipt.window != epoch {
        sites::registration_stale();
        return Err(OUTPUT_COPIED);
    }
    Ok(receipt.ctor)
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

// ----------------------------------------------------------------- sites

const fn site(rva: u64, len: usize, hash: u64, abi: Abi, handler: Handler) -> ReaderSite<State> {
    ReaderSite { code: Fingerprint { rva, len, hash }, abi, handler }
}

type Handler = fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>;

const NO_VECTORS: Abi = Abi { xmm: 0, prologue_stack_bytes: 0 };

/// Hit counts a flip at round 8 (4-2 view 6, 1-1 view 1): `+911900` 782 and
/// 6,644 (per material, the hottest). The others are not in the round 8 table.
/// Coded cost a hit, beyond the shared gate and `reader_<rva>` timing:
/// - `+911900`: one 8 byte read, one receipt shard claim (four ways), one
///   encoder claim and ordered update. No allocation unless the version changes.
/// - `+911ab0` (pass level, always on): one receipt shard claim and one update.
/// - `+a579f0` (per material, technique 2 only): one update.
/// - `+902357`, `+a12e62`, `+a13e82` (raster and scene floats, per pass):
///   one or two shard claims and at most one 8-byte read.
/// - `+90245b` (depth setup): a 64-byte read and one receipt shard claim.
pub(super) static SITES: [ReaderSite<State>; 7] = [
    site(0xa12e62, 8, 0x389a92022c0f284f, NO_VECTORS, scene_rbx),
    site(0xa13e82, 8, 0xea1670a055e503d7, NO_VECTORS, scene_rdi),
    site(0x902357, 7, 0xb1391b5cf3eb27cb, Abi { xmm: 0b11, prologue_stack_bytes: 0 }, raster_constructor),
    site(0x911900, 6, 0x82d75a35aabe38aa, NO_VECTORS, raster_setter),
    // The hook sits after the three prologue pushes `rbp`, `r14`, `rbx`.
    site(0x90245b, 6, 0x039a412d9e36effd, Abi { xmm: 0, prologue_stack_bytes: 24 }, depth_constructor),
    site(0x911ab0, 6, 0x82d75a35aabe38aa, NO_VECTORS, depth_setter),
    site(0xa579f0, 6, 0x82d75a35aabe38aa, NO_VECTORS, reference_setter),
];

const fn call(rva: u64, hash: u64) -> Fingerprint {
    Fingerprint { rva, len: 5, hash }
}

pub(super) static CALLERS: &[Fingerprint] = &[
    // Raster constructor calls: spot, cascade and renderer setup.
    call(0xa12f27, 0x773fe5a5cc814dbc), call(0xa12f55, 0xbe83dc235492754f),
    call(0xa12f83, 0x353bb417068b6359), call(0xa13ec6, 0x856c3ab9a5fa3a75),
    call(0xa13eee, 0x641ac4351627978d), call(0xa13f16, 0xdf0b171664a1a5a5),
    call(0x904d43, 0xd93d56ff902d785f),
    // Depth/stencil constructor call, shadow setup.
    call(0x904d8d, 0x90395b79355bf635),
    // Depth/stencil setter calls, spot and cascade.
    call(0xa12ffc, 0xb26f6dfa1627c6dc), call(0xa13f8f, 0xa33241586c79e274),
    // Raster setter tail jump, and the stencil override calls.
    call(0xa84ed9, 0x71f90895aa82584d),
    call(0xad8ee9, 0xaeebd9ab1d25c55a), call(0xad9556, 0xb5591a35810f06d4),
];

pub(super) fn capture(
    site: &ReaderSite<State>, args: &HookArgs<'_>, capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

fn scene(base: u64, args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let at = base.checked_add(0xa0).ok_or(Loss::Mapping)?;
    let bytes = capture.read::<8>(at).ok_or(Loss::Mapping)?;
    Ok(scene_seen(&tables().scene, args.epoch, word(&bytes, 0), word(&bytes, 4))?)
}

fn scene_rbx(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    scene(args.gpr(3), args, capture)
}

fn scene_rdi(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    scene(args.gpr(7), args, capture)
}

fn lane0(vector: Option<[u8; 16]>) -> Result<u32, Loss> {
    vector.map(|v| word(&v, 0)).ok_or(Loss::Mapping)
}

fn raster_constructor(args: &HookArgs<'_>, _: &Capture<State>) -> Result<(), CaptureFailure> {
    let (x0, x1) = (lane0(args.xmm(0))?, lane0(args.xmm(1))?);
    Ok(raster_constructed(tables(), args.epoch, args.gpr(6) as u32, args.gpr(2) as u32, x0, x1)?)
}

fn raster_setter(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let (encoder, preset) = (args.gpr(7), args.gpr(6));
    let at = preset.checked_add(8).ok_or_else(|| CaptureFailure::for_encoder(Loss::Mapping, encoder))?;
    let bytes = capture.read::<8>(at).ok_or_else(|| CaptureFailure::for_encoder(Loss::Mapping, encoder))?;
    let bias = [word(&bytes, 0), word(&bytes, 4)];
    let recipe = raster_joined(&tables().raster, args.epoch, bias, preset_slot(encoder, preset));
    capture.apply(encoder, |state, _| raster_applied(state, bias, recipe))
}

fn depth_constructor(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let window = sites::epoch();
    let output = args.gpr(7);
    let depth = &tables().depth;
    let Some(bytes) = args.entry_rsp().and_then(|rsp| rsp.checked_add(8))
        .and_then(|at| capture.read::<64>(at))
    else {
        depth.remove(output, args.epoch, sites::remove_registration_entry);
        return Err(Loss::Mapping.into());
    };
    let mut stack: [u32; 8] = std::array::from_fn(|i| word(&bytes, 8 * i));
    // The seventh argument is a byte in the title (`movzx esi,byte`).
    stack[6] &= 0xff;
    let select = [args.gpr(2) as u32, args.gpr(1) as u32, args.gpr(8) as u32, args.gpr(9) as u32];
    let receipt = DepthReceipt { ctor: DepthCtor { select, stack }, mapping: capture.mapping(), window };
    Ok(depth.insert_with_stats(output, args.epoch, receipt, |_, _| true, |added| args.registered(1, added))?)
}

fn depth_setter(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let (encoder, preset) = (args.gpr(7), args.gpr(6));
    let preset = depth_joined(&tables().depth, args.epoch, capture.mapping(), preset);
    let reference = args.gpr(2) as u8;
    capture.apply(encoder, |state, _| depth_applied(state, preset, reference))
}

fn reference_setter(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let reference = args.gpr(6) as u8;
    capture.apply(args.gpr(7), |state, _| reference_overridden(state, reference))
}

// ---------------------------------------------------------------- fields

const MODE: &str = "dynamic.state.raster.mode";
const POLYGON_MODE: &str = "raster.polygon_mode";
const DEPTH_BOUNDS: &str = "raster.depth_bounds_test";
const CULL: &str = "dynamic.state.raster.cull";
const BIAS0: &str = "dynamic.state.raster.bias0";
const BIAS1: &str = "dynamic.state.raster.bias1";
const SCENE: &str = "dynamic.state.raster.scene_floats_equal";
const SELECT: [&str; 4] = [
    "dynamic.state.depth_stencil.select_edx",
    "dynamic.state.depth_stencil.select_ecx",
    "dynamic.state.depth_stencil.select_r8d",
    "dynamic.state.depth_stencil.select_r9d",
];
const STACK: [&str; 8] = [
    "dynamic.state.depth_stencil.stack0",
    "dynamic.state.depth_stencil.stack1",
    "dynamic.state.depth_stencil.stack2",
    "dynamic.state.depth_stencil.stack3",
    "dynamic.state.depth_stencil.stack4",
    "dynamic.state.depth_stencil.stack5",
    "dynamic.state.depth_stencil.stack6",
    "dynamic.state.depth_stencil.stack7",
];
const REFERENCE: &str = "dynamic.state.stencil.reference";
/// The same references under face-free names: `Readers::field` finds only fields with no slot or face.
const REFERENCE_FRONT: &str = "dynamic.state.stencil.reference.front";
const REFERENCE_BACK: &str = "dynamic.state.stencil.reference.back";
const ASPECTS: &str = "dynamic.state.depth_stencil.aspects";

const fn field(name: &'static str, face: Option<Face>, next_rva: u32) -> Field {
    Field {
        name, source: Source::Title, slot: None, face, next_rva,
        lower: LowerLeaf::Missing(NO_LOWER_LEAF), resolve: None,
    }
}

pub(super) static FIELDS: &[Field] = &[
    field(MODE, None, 0x902357),
    field(CULL, None, 0x902357),
    field(BIAS0, None, 0x911900),
    field(BIAS1, None, 0x911900),
    field(SCENE, None, 0xa13e82),
    field(SELECT[0], None, 0x90245b),
    field(SELECT[1], None, 0x90245b),
    field(SELECT[2], None, 0x90245b),
    field(SELECT[3], None, 0x90245b),
    field(STACK[0], None, 0x90245b),
    field(STACK[1], None, 0x90245b),
    field(STACK[2], None, 0x90245b),
    field(STACK[3], None, 0x90245b),
    field(STACK[4], None, 0x90245b),
    field(STACK[5], None, 0x90245b),
    field(STACK[6], None, 0x90245b),
    field(STACK[7], None, 0x90245b),
    field(REFERENCE, Some(Face::Front), 0x911ab0),
    field(REFERENCE, Some(Face::Back), 0x911ab0),
    field(REFERENCE_FRONT, None, 0x911ab0),
    field(REFERENCE_BACK, None, 0x911ab0),
    field(ASPECTS, None, 0x912080),
    field(POLYGON_MODE, None, 0x902350),
    field(DEPTH_BOUNDS, None, 0x902450),
];

pub(super) fn project(field: &Field, state: Option<&State>, member: &FrozenMember<'_>) -> FieldState<Value> {
    match field.name {
        POLYGON_MODE => {
            let result = member.polygon_mode.ok_or("shadow_polygon_flag_unreadable").and_then(|selected| {
                let raster = state.and_then(|state| state.raster).ok_or("constructor_word_unavailable")?;
                let ctor = raster.recipe?;
                (ctor.mode == selected).then_some(Value::U32(selected))
                    .ok_or("shadow_polygon_constructor_mismatch")
            });
            read(result, field)
        }
        DEPTH_BOUNDS => {
            let result = state.and_then(|state| state.depth).ok_or("constructor_word_unavailable")
                .and_then(|depth| depth).map(|ctor| {
                    let [edx, ecx, r8d, _] = ctor.select;
                    Value::U32(((edx | ecx | r8d) >> 3) & 1)
                });
            read(result, field)
        }
        _ => leaf(field, state),
    }
}

fn read(result: Joined<Value>, field: &Field) -> FieldState<Value> {
    match result {
        Ok(value) => FieldState::Read(value),
        Err(reason) => FieldState::Unreadable(TraceId { reason, next_rva: field.next_rva }),
    }
}

fn leaf(field: &Field, state: Option<&State>) -> FieldState<Value> {
    let name = field.name;
    if name == ASPECTS {
        return read(Err(ASPECTS_OWNER), field);
    }
    let Some(state) = state else { return FieldState::Unseen };
    if [REFERENCE, REFERENCE_FRONT, REFERENCE_BACK].contains(&name) {
        let back = name == REFERENCE_BACK || (name == REFERENCE && field.face == Some(Face::Back));
        return state.refs.map_or(FieldState::Unseen, |refs| {
            let value = if back { refs.back } else { refs.front };
            FieldState::Read(Value::U32(u32::from(value)))
        });
    }
    if [MODE, CULL, BIAS0, BIAS1, SCENE].contains(&name) {
        return state.raster.map_or(FieldState::Unseen, |raster| read(raster_value(name, raster), field));
    }
    let index = SELECT.iter().position(|n| *n == name).map(|i| (true, i))
        .or_else(|| STACK.iter().position(|n| *n == name).map(|i| (false, i)));
    match (state.depth, index) {
        (Some(depth), Some((select, i))) => read(depth.map(|ctor| {
            Value::U32(if select { ctor.select[i] } else { ctor.stack[i] })
        }), field),
        _ => FieldState::Unseen,
    }
}

fn raster_value(name: &str, raster: Raster) -> Joined<Value> {
    match name {
        BIAS0 => Ok(Value::FloatBits(raster.bias[0])),
        BIAS1 => Ok(Value::FloatBits(raster.bias[1])),
        MODE => raster.recipe.map(|ctor| Value::U32(ctor.mode)),
        CULL => raster.recipe.map(|ctor| Value::U32(ctor.cull)),
        _ => raster.recipe.map(|ctor| Value::Bool(ctor.scene)),
    }
}

// ------------------------------------------------------- typed raw state

/// The `+90245b` arguments a depth/stencil preset was built from, exactly as the title passed them
/// (`EDX, ECX, R8D, R9D`, then the eight stack words, the seventh its byte). They have no decoded
/// depth or stencil meaning yet, so they are carried as words and never as Vulkan state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct DepthStencilWords {
    pub(in crate::gpu::native_pass) select: [u32; 4],
    pub(in crate::gpu::native_pass) stack: [u32; 8],
}

type Lookup<'a> = &'a mut dyn FnMut(&'static str) -> Result<Value, TraceId>;

fn word_of(value: Lookup<'_>, name: &'static str, unconverted: TraceId) -> Result<u32, TraceId> {
    match value(name)? {
        Value::U32(word) => Ok(word),
        _ => Err(unconverted),
    }
}

/// The constructor words from the members' agreed values. `value` is the caller's agreed lookup
/// under the members' receipt; the first word that does not read keeps its trace, and a value of
/// another form is `unconverted`.
#[allow(dead_code)] // Taken by direct/members/state.rs when the lead wires the depth state.
pub(in crate::gpu::native_pass) fn depth_stencil_words(
    mut value: impl FnMut(&'static str) -> Result<Value, TraceId>, unconverted: TraceId,
) -> Result<DepthStencilWords, TraceId> {
    let mut words = DepthStencilWords { select: [0; 4], stack: [0; 8] };
    for (out, name) in words.select.iter_mut().zip(SELECT).chain(words.stack.iter_mut().zip(STACK)) {
        *out = word_of(&mut value, name, unconverted)?;
    }
    Ok(words)
}

/// The front and back stencil references the encoder last applied (`+911ab0` `DL`, or the
/// `+a579f0` override), from their face-free fields.
#[allow(dead_code)] // Taken by direct/members/state.rs when the lead wires the stencil state.
pub(in crate::gpu::native_pass) fn stencil_references(
    mut value: impl FnMut(&'static str) -> Result<Value, TraceId>, unconverted: TraceId,
) -> Result<[u8; 2], TraceId> {
    let mut reference = |name| word_of(&mut value, name, unconverted)
        .and_then(|word| u8::try_from(word).map_err(|_| unconverted));
    Ok([reference(REFERENCE_FRONT)?, reference(REFERENCE_BACK)?])
}

/// The two float words the raster setter read at preset `+8/+0xc`, sign kept. Which is the
/// constant and which the slope is not decoded, and the title passes no clamp, so they never
/// stand in for the record's three bias words.
#[allow(dead_code)] // Taken by direct/members/state.rs when the lead wires the depth bias.
pub(in crate::gpu::native_pass) fn depth_bias_floats(
    mut value: impl FnMut(&'static str) -> Result<Value, TraceId>, unconverted: TraceId,
) -> Result<[u32; 2], TraceId> {
    let mut float = |name| match value(name)? {
        Value::FloatBits(bits) => Ok(bits),
        _ => Err(unconverted),
    };
    Ok([float(BIAS0)?, float(BIAS1)?])
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPOCH: u64 = 5;
    const E: u64 = 0x10_0000;

    fn tables() -> Tables {
        Tables { raster: Table::new(), depth: Table::new(), scene: Table::new() }
    }

    fn bits(value: f32) -> u32 {
        value.to_bits()
    }

    fn read_of(name: &str, face: Option<Face>, state: Option<&State>) -> FieldState<Value> {
        let field = FIELDS.iter().find(|f| f.name == name && f.face == face).unwrap();
        leaf(field, state)
    }

    fn applied(t: &Tables, state: &mut State, preset: u64, floats: [f32; 2]) {
        // The constructor's result floats are the negated inputs.
        let bias = [bits(floats[0]) ^ SIGN, bits(floats[1]) ^ SIGN];
        let recipe = raster_joined(&t.raster, EPOCH, bias, preset_slot(E, preset));
        raster_applied(state, bias, recipe);
    }

    #[test]
    fn unequal_bias_floats_join_their_own_constructor_and_keep_sign() {
        let t = tables();
        raster_constructed(&t, EPOCH, 0x40, 1, bits(2.5), bits(-0.75)).unwrap();
        raster_constructed(&t, EPOCH, 0x40, 1, bits(4.0), bits(0.5)).unwrap();
        let mut state = State::default();
        applied(&t, &mut state, 0x9000, [2.5, -0.75]);
        let first = Some(&state);
        assert_eq!(read_of(MODE, None, first), FieldState::Read(Value::U32(0x40)));
        assert_eq!(read_of(BIAS0, None, first), FieldState::Read(Value::FloatBits(bits(-2.5))));
        assert_eq!(read_of(BIAS1, None, first), FieldState::Read(Value::FloatBits(bits(0.75))));
        applied(&t, &mut state, 0x9000, [4.0, 0.5]);
        assert_eq!(read_of(BIAS0, None, Some(&state)), FieldState::Read(Value::FloatBits(bits(-4.0))));
        assert_eq!(read_of(BIAS1, None, Some(&state)), FieldState::Read(Value::FloatBits(bits(-0.5))));
    }

    #[test]
    fn spot_presets_with_equal_floats_split_by_encoder_slot() {
        let t = tables();
        for cull in 0..3 {
            raster_constructed(&t, EPOCH, 0x40, cull, bits(1.5), bits(3.0)).unwrap();
        }
        for cull in 0..3 {
            let mut state = State::default();
            applied(&t, &mut state, E + 0x1d8 + 0x10 * u64::from(cull), [1.5, 3.0]);
            assert_eq!(read_of(CULL, None, Some(&state)), FieldState::Read(Value::U32(cull)));
        }
        let mut state = State::default();
        applied(&t, &mut state, 0x5000, [1.5, 3.0]);
        assert_eq!(read_of(CULL, None, Some(&state)), FieldState::Unreadable(TraceId {
            reason: AMBIGUOUS, next_rva: 0x902357,
        }));
    }

    #[test]
    fn fallback_preset_and_a_missing_receipt_have_their_own_reasons() {
        let t = tables();
        raster_constructed(&t, EPOCH, 0x20, 0, 0, 0).unwrap();
        let mut state = State::default();
        applied(&t, &mut state, E + 0x1d8, [0.0, 0.0]);
        assert_eq!(state.raster.unwrap().recipe, Err(FALLBACK_PRESET));
        // Floats stay readable beside the unjoined recipe.
        assert_eq!(read_of(BIAS0, None, Some(&state)), FieldState::Read(Value::FloatBits(SIGN)));
        applied(&t, &mut state, E + 0x1d8, [9.0, 9.0]);
        assert_eq!(state.raster.unwrap().recipe, Err(NOT_SEEN));
    }

    #[test]
    fn a_receipt_of_another_window_never_joins() {
        let t = tables();
        raster_constructed(&t, EPOCH - 1, 0x40, 1, bits(2.0), bits(2.0)).unwrap();
        let bias = [bits(2.0) ^ SIGN, bits(2.0) ^ SIGN];
        assert_eq!(raster_joined(&t.raster, EPOCH, bias, None), Err(NOT_SEEN));
        assert!(raster_joined(&t.raster, EPOCH - 1, bias, None).is_ok());
    }

    #[test]
    fn scene_floats_mark_a_constructor_in_either_order() {
        let t = tables();
        scene_seen(&t.scene, EPOCH, bits(0.25), bits(1.25)).unwrap();
        raster_constructed(&t, EPOCH, 0x40, 0, bits(1.25), bits(0.25)).unwrap();
        raster_constructed(&t, EPOCH, 0x40, 1, bits(7.0), bits(0.25)).unwrap();
        let near = |x0: f32, x1: f32| raster_joined(&t.raster, EPOCH,
            [bits(x0) ^ SIGN, bits(x1) ^ SIGN], None).unwrap().scene;
        assert!(near(1.25, 0.25));
        assert!(!near(7.0, 0.25));
    }

    #[test]
    fn a_later_reference_override_keeps_the_preset_and_replaces_both_faces() {
        let t = tables();
        let ctor = DepthCtor { select: [4, 0x60, 0x700, 0], stack: [0, 0, 0x700, 0, 0, 0, 0xff, 0xff] };
        t.depth.insert(0x7000, REGISTRATION_GENERATION, DepthReceipt {
            ctor, mapping: 1, window: EPOCH,
        }, |_, _| true).unwrap();
        let mut state = State::default();
        depth_applied(&mut state, depth_joined(&t.depth, EPOCH, 1, 0x7000), 0xff);
        let before = state.depth;
        reference_overridden(&mut state, 0x03);
        assert_eq!(state.depth, before);
        assert_eq!(read_of(REFERENCE, Some(Face::Front), Some(&state)), FieldState::Read(Value::U32(3)));
        assert_eq!(read_of(REFERENCE, Some(Face::Back), Some(&state)), FieldState::Read(Value::U32(3)));
        assert_eq!(read_of(SELECT[1], None, Some(&state)), FieldState::Read(Value::U32(0x60)));
        assert_eq!(read_of(STACK[2], None, Some(&state)), FieldState::Read(Value::U32(0x700)));
        assert_eq!(read_of(STACK[6], None, Some(&state)), FieldState::Read(Value::U32(0xff)));
        // A setter after the override wins again.
        depth_applied(&mut state, depth_joined(&t.depth, EPOCH, 1, 0x7000), 0x10);
        assert_eq!(state.refs, Some(Refs { front: 0x10, back: 0x10 }));
    }

    #[test]
    fn a_copied_depth_preset_is_unreadable_but_the_reference_still_reads() {
        let t = tables();
        let ctor = DepthCtor { select: [4, 0x60, 0x700, 0], stack: [0; 8] };
        t.depth.insert(0x7000, REGISTRATION_GENERATION, DepthReceipt {
            ctor, mapping: 1, window: EPOCH,
        }, |_, _| true).unwrap();
        let mut state = State::default();
        depth_applied(&mut state, depth_joined(&t.depth, EPOCH, 1, 0x8000), 0xff);
        assert_eq!(read_of(SELECT[0], None, Some(&state)), FieldState::Unreadable(TraceId {
            reason: OUTPUT_COPIED, next_rva: 0x90245b,
        }));
        assert_eq!(read_of(REFERENCE, Some(Face::Front), Some(&state)), FieldState::Read(Value::U32(0xff)));
    }

    #[test]
    fn absent_state_is_unseen_and_aspects_name_their_owner() {
        let state = State::default();
        for name in [MODE, BIAS1, SELECT[3], STACK[7]] {
            assert_eq!(read_of(name, None, Some(&state)), FieldState::Unseen);
            assert_eq!(read_of(name, None, None), FieldState::Unseen);
        }
        assert_eq!(read_of(REFERENCE, Some(Face::Back), Some(&state)), FieldState::Unseen);
        assert_eq!(read_of(ASPECTS, None, Some(&state)), FieldState::Unreadable(TraceId {
            reason: ASPECTS_OWNER, next_rva: 0x912080,
        }));
    }

    #[test]
    fn a_repeated_setter_changes_nothing() {
        let t = tables();
        raster_constructed(&t, EPOCH, 0x40, 2, bits(1.0), bits(1.0)).unwrap();
        let mut state = State::default();
        applied(&t, &mut state, E + 0x1f8, [1.0, 1.0]);
        let once = state;
        applied(&t, &mut state, E + 0x1f8, [1.0, 1.0]);
        assert_eq!(state, once);
    }

    #[test]
    fn a_full_shard_cannot_turn_conflicting_receipts_into_a_unique_join() {
        let table = Table::<u32>::new();
        for recipe in 0..WAYS as u32 {
            table.insert(1, EPOCH, recipe, u32::eq).unwrap();
        }
        assert_eq!(table.insert(1, EPOCH, 9, u32::eq), Err(Loss::Full));
        assert_eq!(table.lookup(1, EPOCH, |_| panic!("incomplete shard")), Err(Loss::MissedObservation));
        table.insert(1, EPOCH + 1, 10, u32::eq).unwrap();
        let mut seen = None;
        table.lookup(1, EPOCH + 1, |v| seen = Some(*v)).unwrap();
        assert_eq!(seen, Some(10));
    }

    #[test]
    fn declared_sites_do_not_overlap_and_declare_the_prologue() {
        for (i, a) in SITES.iter().enumerate() {
            for b in &SITES[i + 1..] {
                let (a, b) = (a.code, b.code);
                assert!(a.rva + a.len as u64 <= b.rva || b.rva + b.len as u64 <= a.rva, "{:#x}", a.rva);
            }
        }
        let depth = SITES.iter().find(|s| s.code.rva == 0x90245b).unwrap();
        assert_eq!(depth.abi.prologue_stack_bytes, 24);
        let raster = SITES.iter().find(|s| s.code.rva == 0x902357).unwrap();
        assert_eq!(raster.abi.xmm, 0b11);
        assert_eq!(SITES.len(), 7);
    }

    #[test]
    fn every_field_has_a_unique_name_and_face() {
        for (i, a) in FIELDS.iter().enumerate() {
            assert!(FIELDS[i + 1..].iter().all(|b| a.name != b.name || a.face != b.face), "{}", a.name);
        }
    }

    const UNCONVERTED: TraceId = TraceId { reason: "reader_value_unconverted", next_rva: 0 };
    const UNSEEN: TraceId = TraceId { reason: "test_unseen", next_rva: 0 };

    fn values(state: Option<&State>) -> impl Fn(&'static str) -> Result<Value, TraceId> + '_ {
        move |name| match read_of(name, None, state) {
            FieldState::Read(value) => Ok(value),
            FieldState::Unreadable(trace) => Err(trace),
            _ => Err(UNSEEN),
        }
    }

    #[test]
    fn typed_raw_state_carries_the_exact_title_words_and_face_free_references() {
        let ctor = DepthCtor { select: [0x9, 0x2, 0x0, 0x7], stack: [1, 0, 3, 0xff, 2, 8, 0x7f, 0] };
        let mut state = State::default();
        depth_applied(&mut state, Ok(ctor), 0x40);
        raster_applied(&mut state, [bits(-1.5), bits(2.0)], Err(NOT_SEEN));
        assert_eq!(depth_stencil_words(values(Some(&state)), UNCONVERTED),
            Ok(DepthStencilWords { select: ctor.select, stack: ctor.stack }));
        assert_eq!(stencil_references(values(Some(&state)), UNCONVERTED), Ok([0x40, 0x40]));
        // The floats read beside an unjoined recipe, sign kept.
        assert_eq!(depth_bias_floats(values(Some(&state)), UNCONVERTED), Ok([bits(-1.5), bits(2.0)]));
        reference_overridden(&mut state, 0x43);
        assert_eq!(read_of(REFERENCE_FRONT, None, Some(&state)), FieldState::Read(Value::U32(0x43)));
        assert_eq!(read_of(REFERENCE_BACK, None, Some(&state)), read_of(REFERENCE, Some(Face::Back), Some(&state)));
        assert_eq!(stencil_references(values(Some(&state)), UNCONVERTED), Ok([0x43, 0x43]));
    }

    #[test]
    fn typed_raw_state_keeps_each_refusal_and_never_converts_another_form() {
        let mut copied = State::default();
        depth_applied(&mut copied, Err(OUTPUT_COPIED), 0x40);
        assert_eq!(depth_stencil_words(values(Some(&copied)), UNCONVERTED),
            Err(TraceId { reason: OUTPUT_COPIED, next_rva: 0x90245b }));
        // No raster setter yet: unseen, never zero floats.
        assert_eq!(depth_bias_floats(values(Some(&copied)), UNCONVERTED), Err(UNSEEN));
        assert_eq!(stencil_references(values(None), UNCONVERTED), Err(UNSEEN));
        let float = |_: &'static str| Ok(Value::FloatBits(1));
        assert_eq!(depth_stencil_words(float, UNCONVERTED), Err(UNCONVERTED));
        let wide = |_: &'static str| Ok(Value::U32(0x100));
        assert_eq!(stencil_references(wide, UNCONVERTED), Err(UNCONVERTED));
        let word = |_: &'static str| Ok(Value::U32(1));
        assert_eq!(depth_bias_floats(word, UNCONVERTED), Err(UNCONVERTED));
    }
}
