//! Topology and index reader group (class 1 values from the game's own calls).
//!
//! The group follows the title's input assembly state in the order the game
//! states it. A primitive request lands in `topology`. An index request lands
//! in `base`, `count` and `width`, with the title's own send rules applied:
//! force or a changed base sends base and count, and the width byte has its
//! own guard. The encoder's cached base and width at `E+0x198` and `E+0x1a0`
//! are the title's own comparison inputs, so the hook reads them before the
//! title acts and decides, as the title does, what the encoder holds after.
//!
//! Nothing here reads a command word, a prepared register pair, a patched
//! register array or the port's register state. The shader binary store is
//! not touched. The static vertex stream source belongs to the bindings lane.
//!
//! Index source range: the walk binds the cull's own source index descriptor
//! (`S+8` is `geom+8`, TRACE-5A). No game path writes the compacted output
//! into `S+8` or `E+0x198`. This lane records the bound source range only.
//! The compacted-index question stays open and is not answered here.
//!
//! Restart and discard carry the named console reset source. Comparison
//! admits either value only after the scored window's setter census.

use super::super::game::TraceId;
use super::super::{setters, tables};
use super::sites::{Abi, Fingerprint, HookArgs};
use super::state::Loss;
use super::types::{
    Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value,
};
use crate::gpu::desc;

/// Triangle list, the literal the title requests at `+ab629c`.
const TRIANGLE_LIST: u32 = 4;
/// Rectangle list request at `+913bb0`. A5 has no Vulkan topology for it.
const RECTANGLE_REQUEST: u32 = 7;
/// Count the pre-walk submits with its base at `+ab620d`.
const PREWALK_COUNT: u32 = 0x1c0_0000;
/// Width selector the pre-walk sets at `+ab6244`. One is four-byte indices.
const PREWALK_WIDTH_SELECTOR: u32 = 1;

const FORCE_FLAG_OFFSET: u64 = 8;
const CACHED_BASE_OFFSET: u64 = 0x198;

/// The reaching input assembly values on one encoder.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct State {
    /// Primitive selector the title requested last (VGT primitive type).
    topology: Option<u32>,
    base: Option<u64>,
    count: Option<u32>,
    /// Element width in bytes.
    width: Option<u32>,
}

super::state::version_fields!(
    topology: Option<u32>,
    base: Option<u64>,
    count: Option<u32>,
    width: Option<u32>,
);

/// One index request: base, the word that carries width bits, and count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndexRequest {
    base: u64,
    high: u32,
    count: u32,
}

impl IndexRequest {
    /// Words in the title's order: base low, the base high and width word,
    /// then the count. The state run record at `S+8` and the descriptor given
    /// to `+9142c0` share this layout.
    fn from_bytes(words: [u8; 12]) -> Self {
        let word = |at: usize| u32::from_le_bytes([words[at], words[at + 1], words[at + 2], words[at + 3]]);
        let high = word(4);
        Self { base: desc::buffer_address(word(0), high), high, count: word(8) }
    }

    /// The title's width test: four-byte when the masked field equals 0x40000.
    fn wide(self) -> bool {
        self.high & 0x3fff_0000 == 0x4_0000
    }

    fn width(self) -> u32 {
        element_width(u32::from(self.wide()))
    }
}

fn element_width(selector: u32) -> u32 {
    desc::index_element_width(selector).unwrap_or(0)
}

/// The title's own comparison inputs, read from the encoder before it acts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cache {
    force: bool,
    base: u64,
    width: u8,
}

fn request_topology(state: &mut State, selector: u32) {
    state.topology = Some(selector);
}

/// What the encoder holds after the title's index setter ran.
fn request_index(state: &mut State, cache: Cache, request: IndexRequest) {
    // Base: sent on force or a change, else the cache already equals it.
    state.base = Some(request.base);
    // Count has no comparison of its own. It rides with a base send, and an
    // unsent count leaves the earlier effective count (or none) in place.
    if cache.force || cache.base != request.base {
        state.count = Some(request.count);
    }
    // Width: sent on force or a changed byte, else the cache already equals it.
    state.width = Some(request.width());
}

fn prewalk_base(state: &mut State, base: u64) {
    state.base = Some(base);
    state.count = Some(PREWALK_COUNT);
}

fn prewalk_width(state: &mut State) {
    state.width = Some(element_width(PREWALK_WIDTH_SELECTOR));
}

fn miss<T>(why: Loss) -> Result<T, CaptureFailure> {
    Err(why.into())
}

/// Reads the encoder pointer stored at `holder` (the section context `C`).
fn encoder_of(capture: &Capture<State>, holder: u64) -> Result<u64, CaptureFailure> {
    match capture.read::<8>(holder).map(u64::from_le_bytes) {
        Some(encoder) if encoder != 0 => Ok(encoder),
        _ => miss(Loss::Encoder),
    }
}

fn cache_of(capture: &Capture<State>, encoder: u64) -> Result<Cache, CaptureFailure> {
    let force = capture.read::<1>(encoder.wrapping_add(FORCE_FLAG_OFFSET));
    let cached = capture.read::<9>(encoder.wrapping_add(CACHED_BASE_OFFSET));
    match (force, cached) {
        (Some(force), Some(cached)) => Ok(Cache {
            force: force[0] & 1 != 0,
            base: u64::from_le_bytes(cached[..8].try_into().unwrap()),
            width: cached[8],
        }),
        _ => Err(CaptureFailure::for_encoder(Loss::Mapping, encoder)),
    }
}

fn index_update(capture: &Capture<State>, encoder: u64, words: [u8; 12]) -> Result<(), CaptureFailure> {
    let cache = cache_of(capture, encoder)?;
    let request = IndexRequest::from_bytes(words);
    capture.apply(encoder, |state, _| request_index(state, cache, request))
}

// +ab629c/7. RBX=C, E=[C]. Runs before the equality branch, so a cache hit
// still records the title's choice.
fn section_topology(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let encoder = encoder_of(capture, args.gpr(3))?;
    capture.apply(encoder, |state, _| request_topology(state, TRIANGLE_LIST))
}

// +914360, +914430, +914510 (6 each). RDI=E, ESI=primitive.
fn topology_writer(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let selector = args.gpr(6) as u32;
    capture.apply(args.gpr(7), |state, _| request_topology(state, selector))
}

// +913bb0/6. RDI=E. The function requests literal 7.
fn rectangle_topology(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    capture.apply(args.gpr(7), |state, _| request_topology(state, RECTANGLE_REQUEST))
}

// +9142c0/6. RDI=E, RSI=descriptor (+0 base low, +4 high and width, +8 count).
fn index_descriptor(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let encoder = args.gpr(7);
    let Some(words) = capture.read::<12>(args.gpr(6)) else { return Err(CaptureFailure::for_encoder(Loss::Mapping, encoder)) };
    index_update(capture, encoder, words)
}

// +ad8e38/5. R14=C, E=[C], S=R15+RBX. Words at S+8, S+0xc and S+0x10.
fn index_run(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let encoder = encoder_of(capture, args.gpr(14))?;
    let run = args.gpr(15).wrapping_add(args.gpr(3));
    let Some(words) = capture.read::<12>(run.wrapping_add(8)) else { return Err(CaptureFailure::for_encoder(Loss::Mapping, encoder)) };
    index_update(capture, encoder, words)
}

// +ab6212/7, taken path only. R13=E, R12=base. The count literal went with it.
fn prewalk_index_base(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let base = args.gpr(12);
    capture.apply(args.gpr(13), |state, _| prewalk_base(state, base))
}

// +ab6244/8, taken path only. R13=E. The width call with selector 1 just ran.
fn prewalk_index_width(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    capture.apply(args.gpr(13), |state, _| prewalk_width(state))
}

const ABI: Abi = Abi { xmm: 0, prologue_stack_bytes: 0 };

const fn site(
    rva: u64, len: usize, hash: u64,
    handler: fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>,
) -> ReaderSite<State> {
    ReaderSite { code: Fingerprint { rva, len, hash }, abi: ABI, handler }
}

/// Sites, expected hits a flip, and the coded cost of one hit. Hits a flip
/// are not measured for this group. Bounds come from round 8: about 11,742
/// draws a flip at 1-1 and 2,395 at 4-2, and about 870 family 1 members at
/// 1-1 in walks of about 29 members. The shared layer prices every site on its
/// own `reader_<rva>` row. A hit is one gate load and dispatch, one `Capture`
/// (one acquire load), the listed checked reads, and one ordered `apply`
/// (which reads the command object, 8 bytes, and updates one bounded slot).
///
/// - `+ab629c/7` per-draw site, its own enable bit, to stay off by default
///   until measured. Expected about 30 hits a flip at 1-1 if once per family 1
///   walk, 4-2 not derivable. Cost: 1 read (8 bytes) plus the apply read.
/// - `+914360/6`, `+914430/6`, `+914510/6`, `+913bb0/6` take their values from
///   registers. Expected at most one hit per draw of any family (up to about
///   11.7k a flip at 1-1, 2.4k at 4-2). Cost: no own read, apply read only.
/// - `+9142c0/6` index setter. Same bound as the helpers. Cost: 3 reads
///   (12 + 1 + 9 bytes) plus the apply read.
/// - `+ad8e38/5` inline setter in the family walk. At most one hit per state
///   run change, bounded by members (about 870 a flip at 1-1). Cost: 4 reads
///   (8 + 12 + 1 + 9 bytes) plus the apply read.
/// - `+ab6212/7` and `+ab6244/8` pre-walk writes, taken branch only. At most
///   one hit per walk. Cost: no own read, apply read only.
pub(super) static SITES: [ReaderSite<State>; 9] = [
    site(0xab629c, 7, 0x79b056ebecaa558d, section_topology),
    site(0x914360, 6, 0x82d75a35aabe38aa, topology_writer),
    site(0x914430, 6, 0x82d75a35aabe38aa, topology_writer),
    site(0x914510, 6, 0x82d75a35aabe38aa, topology_writer),
    site(0x913bb0, 6, 0x82d75a35aabe38aa, rectangle_topology),
    site(0x9142c0, 6, 0x82d75a35aabe38aa, index_descriptor),
    site(0xad8e38, 5, 0xee2be4fa5817a118, index_run),
    site(0xab6212, 7, 0xe7ab530ca864a095, prewalk_index_base),
    site(0xab6244, 8, 0x9706c65ead17a205, prewalk_index_width),
];

/// Caller code that identifies each source: the literals, the compare and the
/// store of the request, and the width guard.
pub(super) const CALLERS: &[Fingerprint] = &[
    Fingerprint { rva: 0xab629c, len: 28, hash: 0xeffc5d3288e0865f },
    Fingerprint { rva: 0xab61e0, len: 108, hash: 0xbc37f6627bac741e },
    Fingerprint { rva: 0xad8e38, len: 143, hash: 0xc03a0b8e47a08789 },
    Fingerprint { rva: 0x9142c0, len: 157, hash: 0x0629160a7545e711 },
    Fingerprint { rva: 0x91436e, len: 30, hash: 0x01e0ddb9b700252a },
    Fingerprint { rva: 0x91443e, len: 37, hash: 0x749366a24a5696c0 },
    Fingerprint { rva: 0x91451b, len: 33, hash: 0x77386a4ad2d9ecb0 },
    Fingerprint { rva: 0x913bba, len: 31, hash: 0x1cfc38d94fb240b0 },
];

const TOPOLOGY_NEXT: u32 = 0xab629c;
const RESTART_DISCARD_NEXT: u32 = 0x914360;

const fn field(name: &'static str, next_rva: u32, lower: LowerLeaf) -> Field {
    Field { name, source: Source::Title, slot: None, face: None, next_rva, lower, resolve: None }
}

pub(super) const FIELDS: &[Field] = &[
    field("pipeline.topology", TOPOLOGY_NEXT, LowerLeaf::Topology),
    field("index.base", 0xad8e38, LowerLeaf::IndexBase),
    field("index.count", 0xad8e75, LowerLeaf::IndexCount),
    field("index.width", 0xad8e91, LowerLeaf::IndexWidth),
    Field {
        source: Source::ConsoleReset(setters::Field::Restart),
        ..field("pipeline.primitive_restart", RESTART_DISCARD_NEXT, LowerLeaf::PrimitiveRestart)
    },
    Field {
        source: Source::ConsoleReset(setters::Field::Discard),
        ..field("pipeline.rasterizer_discard", RESTART_DISCARD_NEXT, LowerLeaf::RasterizerDiscard)
    },
];

fn topology_value(selector: u32, next_rva: u32) -> FieldState<Value> {
    match tables::primitive_topology(selector) {
        Ok(topology) => FieldState::Read(Value::U32(topology.as_raw() as u32)),
        Err(_) => FieldState::Unreadable(TraceId { reason: "topology_not_admitted_by_a5", next_rva }),
    }
}

fn leaf<T>(value: Option<T>, make: impl FnOnce(T) -> Value) -> FieldState<Value> {
    value.map_or(FieldState::Unseen, |value| FieldState::Read(make(value)))
}

fn value_of(field: &Field, state: Option<&State>) -> FieldState<Value> {
    if let Source::ConsoleReset(reset) = field.source {
        let (value, source) = reset.reset();
        return FieldState::Read(Value::ConsoleReset { value: value != 0, source });
    }
    let state = state.copied();
    match field.name {
        "pipeline.topology" => state.and_then(|s| s.topology)
            .map_or(FieldState::Unseen, |selector| topology_value(selector, field.next_rva)),
        "index.base" => leaf(state.and_then(|s| s.base), Value::Address),
        "index.count" => leaf(state.and_then(|s| s.count), Value::U32),
        "index.width" => leaf(state.and_then(|s| s.width), Value::U32),
        _ => FieldState::Unreadable(TraceId { reason: "unknown_assembly_field", next_rva: field.next_rva }),
    }
}

/// The index the encoder holds at a member's issue, as the title's send rules left it: base,
/// count and element width in bytes. A part never stated stays unseen, never a default.
pub(super) fn reaching_index(state: Option<&State>) -> Result<ReachingIndex, TraceId> {
    match state.copied() {
        Some(State { base: Some(base), count: Some(count), width: Some(width), .. }) => {
            Ok(ReachingIndex { base, count, width })
        }
        _ => Err(TraceId { reason: "index_state_unseen", next_rva: 0xad8e38 }),
    }
}

use crate::gpu::native_pass::direct::members::ReachingIndex;

// The group uses statically initialized storage.
pub(super) fn install() {}

pub(super) fn capture(
    site: &ReaderSite<State>, args: &HookArgs<'_>, capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

pub(super) fn project(field: &Field, state: Option<&State>, _member: &FrozenMember<'_>) -> FieldState<Value> {
    value_of(field, state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::titlefix::fnv1a;

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
    }

    fn request(base: u64, count: u32, wide: bool) -> IndexRequest {
        IndexRequest { base, high: if wide { 0x4_0000 } else { 0 }, count }
    }

    fn cache(force: bool, base: u64, width: u8) -> Cache {
        Cache { force, base, width }
    }

    fn read(state: &State, name: &str) -> FieldState<Value> {
        let field = FIELDS.iter().find(|field| field.name == name).unwrap();
        value_of(field, Some(state))
    }

    #[test]
    fn site_and_caller_fingerprints_match_the_documented_bytes() {
        let sites = [
            (0xab629c, "488b3bf6470801"), (0x914360, "554889e54157"), (0x914430, "554889e54157"),
            (0x914510, "554889e54157"), (0x913bb0, "554889e54157"), (0x9142c0, "554889e54157"),
            (0xad8e38, "418b441f0c"), (0xab6212, "4d89a598010000"), (0xab6244, "41c685a001000001"),
        ];
        assert_eq!(sites.len(), SITES.len());
        for (site, (rva, bytes)) in SITES.iter().zip(sites) {
            let bytes = hex(bytes);
            assert_eq!((site.code.rva, site.code.len, site.code.hash), (rva, bytes.len(), fnv1a(&bytes)));
        }
        let callers = [
            (0xab629c, "488b3bf6470801750983bfa4010000047434c787a401000004000000"),
            (0xab61e0, "8b2b4c8b603041f6450801750bb0014d39a598010000742c498b7d004c89e6e8ec4f2501498b7d00be0000c001e8ee4f25014d89a5980100004c8b2b41f64508010f94c084c0740a4180bda001000001741a498b7d00be0100000031d231c9e89c4f250141c685a001000001"),
            (0xad8e38, "418b441f0c4d8b36458b6c1f080fb7c848c1e1204909cd41f6460801750bb1014d39ae980100007430488b5d88498b3e4c89ee448b7b10e87c232301498b3e4489fee8812323014d89ae9801000041f64608018b430c0f94c1250000ff3f4531ed3d000004000f94c084c97409413886a00100007419498b3e4188c531d231c94489eee8202323014588aea0010000"),
            (0x9142c0, "554889e5415741564154538b4604448b364889fb0fb7c848c1e1204909cef6470801750bb1014c39b3980100007430488b3b448b7e084989f44c89f6e8ef6e3f01488b3b4489fee8f46e3f014c89b398010000f6430801418b4424040f94c1250000ff3f4531f63d000004000f94c084c974083883a00100007419488b3b4188c631d231c94489f6e8936e3f014488b3a00100005b415c415e415f5dc3"),
            (0x91436e, "f647080189cb4189d64189f07509443987a40100007471448987a4010000"),
            (0x91443e, "f64708014589c44189ce4189d74189f04889fb7509443983a40100007468448983a4010000"),
            (0x91451b, "8b470889d34189f04989fea801750b31c9453986a40100007474458986a4010000"),
            (0x913bba, "8b47084889fba801750b31c983bba4010000077476c783a401000007000000"),
        ];
        assert_eq!(callers.len(), CALLERS.len());
        for (caller, (rva, bytes)) in CALLERS.iter().zip(callers) {
            let bytes = hex(bytes);
            assert_eq!((caller.rva, caller.len, caller.hash), (rva, bytes.len(), fnv1a(&bytes)));
        }
    }

    #[test]
    fn sites_never_overlap_and_the_per_draw_site_stands_alone() {
        for (i, a) in SITES.iter().enumerate() {
            for b in &SITES[i + 1..] {
                assert!(
                    a.code.rva + a.code.len as u64 <= b.code.rva || b.code.rva + b.code.len as u64 <= a.code.rva,
                    "{:#x} overlaps {:#x}", a.code.rva, b.code.rva,
                );
            }
        }
        assert_eq!(SITES.iter().filter(|site| site.code.rva == 0xab629c).count(), 1);
        let names: Vec<_> = FIELDS.iter().map(|field| field.name).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len());
    }

    #[test]
    fn index_words_split_base_high_bits_and_width() {
        let words = |low: u32, high: u32, count: u32| {
            let mut bytes = [0; 12];
            bytes[..4].copy_from_slice(&low.to_le_bytes());
            bytes[4..8].copy_from_slice(&high.to_le_bytes());
            bytes[8..].copy_from_slice(&count.to_le_bytes());
            IndexRequest::from_bytes(bytes)
        };
        let wide = words(0x1000, 0x0004_0003, 77);
        assert_eq!((wide.base, wide.count, wide.width()), (0x3_0000_1000, 77, 4));
        let narrow = words(0x1000, 0x0008_0003, 5);
        assert_eq!(narrow.width(), 2);
        // Bits outside the 16-bit base field and the masked width field are ignored.
        let noisy = words(0, 0xc004_ffff, 1);
        assert_eq!((noisy.base, noisy.width()), (0xffff_0000_0000, 4));
        assert_eq!(words(0, 0x0005_0000, 1).width(), 2);
    }

    #[test]
    fn equal_base_with_a_different_count_leaves_the_count_alone() {
        let mut state = State::default();
        request_index(&mut state, cache(false, 0, 0), request(0x8000, 10, false));
        assert_eq!((state.base, state.count), (Some(0x8000), Some(10)));
        request_index(&mut state, cache(false, 0x8000, 0), request(0x8000, 99, false));
        assert_eq!((state.base, state.count), (Some(0x8000), Some(10)));
        request_index(&mut state, cache(false, 0x8000, 0), request(0x9000, 99, false));
        assert_eq!((state.base, state.count), (Some(0x9000), Some(99)));
    }

    #[test]
    fn force_sends_even_when_the_cache_matches() {
        let mut state = State::default();
        request_index(&mut state, cache(true, 0x8000, 1), request(0x8000, 42, true));
        assert_eq!((state.base, state.count, state.width), (Some(0x8000), Some(42), Some(4)));
    }

    #[test]
    fn width_is_independent_of_base_and_count() {
        let mut state = State::default();
        request_index(&mut state, cache(false, 0, 0), request(0x8000, 10, false));
        assert_eq!(state.width, Some(2));
        // Same base and count, only the width byte differs.
        request_index(&mut state, cache(false, 0x8000, 0), request(0x8000, 10, true));
        assert_eq!((state.base, state.count, state.width), (Some(0x8000), Some(10), Some(4)));
        // A new base with an unchanged width keeps the width.
        request_index(&mut state, cache(false, 0x8000, 1), request(0x9000, 3, true));
        assert_eq!((state.count, state.width), (Some(3), Some(4)));
    }

    #[test]
    fn a_skipped_count_after_encoder_reuse_stays_unseen() {
        let mut state = State::default();
        request_index(&mut state, cache(false, 0x8000, 0), request(0x8000, 10, false));
        assert_eq!(read(&state, "index.base"), FieldState::Read(Value::Address(0x8000)));
        assert_eq!(read(&state, "index.width"), FieldState::Read(Value::U32(2)));
        assert_eq!(read(&state, "index.count"), FieldState::Unseen);
        // A new generation starts from the default state.
        assert!(State::default() == State::default());
        for name in ["pipeline.topology", "index.base", "index.count", "index.width"] {
            let field = FIELDS.iter().find(|field| field.name == name).unwrap();
            assert_eq!(value_of(field, None), FieldState::Unseen);
            assert_eq!(value_of(field, Some(&State::default())), FieldState::Unseen);
        }
    }

    #[test]
    fn prewalk_writes_carry_the_literal_count_and_four_byte_width() {
        let mut state = State::default();
        prewalk_base(&mut state, 0x7000_1234_5678);
        prewalk_width(&mut state);
        assert_eq!(read(&state, "index.base"), FieldState::Read(Value::Address(0x7000_1234_5678)));
        assert_eq!(read(&state, "index.count"), FieldState::Read(Value::U32(0x1c0_0000)));
        assert_eq!(read(&state, "index.width"), FieldState::Read(Value::U32(4)));
    }

    #[test]
    fn topology_reads_exact_a5_values_and_the_last_request_wins() {
        use ash::vk::PrimitiveTopology as P;
        let mut state = State::default();
        let want = |topology: P| FieldState::Read(Value::U32(topology.as_raw() as u32));
        request_topology(&mut state, TRIANGLE_LIST);
        assert_eq!(read(&state, "pipeline.topology"), want(P::TRIANGLE_LIST));
        request_topology(&mut state, 5);
        assert_eq!(read(&state, "pipeline.topology"), want(P::TRIANGLE_FAN));
        request_topology(&mut state, 6);
        assert_eq!(read(&state, "pipeline.topology"), want(P::TRIANGLE_STRIP));
        // The rectangle request has no Vulkan topology, so it is named, not guessed.
        request_topology(&mut state, RECTANGLE_REQUEST);
        assert_eq!(read(&state, "pipeline.topology"), FieldState::Unreadable(TraceId {
            reason: "topology_not_admitted_by_a5", next_rva: TOPOLOGY_NEXT,
        }));
        request_topology(&mut state, TRIANGLE_LIST);
        assert_eq!(read(&state, "pipeline.topology"), want(P::TRIANGLE_LIST));
    }

    #[test]
    fn restart_and_discard_keep_their_console_sources() {
        let state = State { topology: Some(4), base: Some(1), count: Some(2), width: Some(4) };
        for name in ["pipeline.primitive_restart", "pipeline.rasterizer_discard"] {
            let (_, source) = setters::Field::for_state(name).unwrap().reset();
            assert_eq!(read(&state, name), FieldState::Read(Value::ConsoleReset { value: false, source }));
        }
    }
}
