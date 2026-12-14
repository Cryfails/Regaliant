//! Shader declarations from the title's successful bundle registration.

use std::cell::{Cell, RefCell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::super::cost::reader::{Phase, PhaseTimer};
use super::super::game::TraceId;
use super::sites::{self, Abi, Fingerprint, HookArgs, REGISTRATION_GENERATION};
use super::state::{Loss, UNKNOWN_SINCE_ENABLE};
use super::types::{Capture, CaptureFailure, Field, FieldState, FrozenMember, HeaderInput, LowerLeaf, ProgramOrigin, ReaderSite, ShaderStage, Source, Value};

const PIXEL: u8 = 1;
const VERTEX: u8 = 2;
const HEADER_BYTES: usize = 0x60;
// The pair count is an unsigned byte at header+0x5b.
pub(in crate::gpu::native_pass) const PACKET_PAIR_LIMIT: usize = u8::MAX as usize;
const MAX_EXTENT: u32 = 2 * 1024 * 1024;
const MAX_SEMANTICS: usize = 32;

const PS_WAVE: u32 = 0x1b6;
const VS_WAVE: u32 = 0x2d5;
const PS_INPUT_ADDR: u32 = 0x1b4;
const COLOR_FORMAT: u32 = 0x1c5;
const EXPORT_CONTROL: u32 = 0x203;
const Z_FORMAT: u32 = 0x1c4;

// RPERF-D095. One group contains both export-control and Z-format inputs.
pub(in crate::gpu::native_pass) const HEADER_PAIR_GROUPS: usize = 5;
pub(in crate::gpu::native_pass) const HEADER_PAIR_REGISTERS: [u32; 6] = [
    VS_WAVE, PS_WAVE, PS_INPUT_ADDR, COLOR_FORMAT, EXPORT_CONTROL, Z_FORMAT,
];
const PS_PAIRS: [u32; 5] = [PS_WAVE, PS_INPUT_ADDR, COLOR_FORMAT, EXPORT_CONTROL, Z_FORMAT];

type Read<'a> = dyn Fn(u64, &mut [u8]) -> Option<()> + 'a;

fn bytes<const N: usize>(read: &Read<'_>, base: u64, offset: u64) -> Option<[u8; N]> {
    let mut result = [0; N];
    read(base.checked_add(offset)?, &mut result)?;
    Some(result)
}

fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

fn address(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

fn half(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    header: u64,
    entry: u64,
    size: u32,
    header_size: u32,
    stage: u8,
    sh_start: u64,
    sh_end: u64,
}

impl Layout {
    fn decode(header: u64, data: &[u8; HEADER_BYTES]) -> Option<Self> {
        let entry = address(data, 0x10);
        let size = word(data, 0x44);
        let header_size = word(data, 0x40);
        let stage = data[0x5a];
        let aligned_size = (u64::from(size) + 0xff) & !0xff;
        if word(data, 0) != 0x3433_3231 || word(data, 4) != 0x18
            || stage > VERTEX || !(1..=MAX_EXTENT).contains(&size)
            || !(HEADER_BYTES as u32..=MAX_EXTENT).contains(&header_size)
            || header & 0xff != 0 || entry == 0
            || header.checked_sub(aligned_size) != Some(entry)
        {
            return None;
        }
        header.checked_add(u64::from(header_size))?;
        let sh_start = address(data, 0x20);
        let sh_end = sh_start.checked_add(u64::from(data[0x5c]) * 8)?;
        Some(Self { header, entry, size, header_size, stage, sh_start, sh_end })
    }

    fn contains(self, ptr: u64, len: usize) -> bool {
        ptr >= self.header + HEADER_BYTES as u64
            && ptr.checked_add(len as u64).is_some_and(|end| {
                end <= self.header + u64::from(self.header_size)
                    && (self.sh_start == self.sh_end || end <= self.sh_start || ptr >= self.sh_end)
            })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Pair {
    #[default]
    Missing,
    Value(u32),
    Unreadable,
}

impl Pair {
    fn see(&mut self, value: Option<u32>) {
        *self = match (*self, value) {
            (Self::Missing, Some(value)) => Self::Value(value),
            (Self::Value(prior), Some(value)) if prior == value => Self::Value(value),
            _ => Self::Unreadable,
        };
    }

    fn get(self) -> Option<u32> {
        match self {
            Self::Value(value) => Some(value),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ExportKinds {
    pub(in crate::gpu::native_pass) depth: bool,
    pub(in crate::gpu::native_pass) stencil_test: bool,
    pub(in crate::gpu::native_pass) stencil_op: bool,
    pub(in crate::gpu::native_pass) coverage_to_mask: bool,
    pub(in crate::gpu::native_pass) sample_mask: bool,
    pub(in crate::gpu::native_pass) z_format: u8,
}

impl ExportKinds {
    /// The export kinds of a pixel header's export-control and Z-format pair values.
    fn decode(flags: u32, z: u32) -> Option<Self> {
        let z_format = (z & 0xf) as u8;
        if z_format > 9 || (flags & 0x107 != 0 && z_format == 0) {
            return None;
        }
        Some(Self {
            depth: flags & 1 != 0,
            stencil_test: flags & 2 != 0,
            stencil_op: flags & 4 != 0,
            coverage_to_mask: flags & (1 << 7) != 0,
            sample_mask: flags & (1 << 8) != 0,
            z_format,
        })
    }
}

#[cfg(test)]
impl HeaderInput {
    /// The early-tests input a pixel header's export-control and Z-format pair values decode to.
    pub(in crate::gpu::native_pass) fn early_tests(flags: u32, z: u32) -> Option<Self> {
        ExportKinds::decode(flags, z).map(|exports| Self::EarlyTests { enabled: flags & (1 << 12) != 0, exports })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HeaderPairs {
    wave: Option<u8>,
    input_address: Option<u32>,
    color_formats: Option<[u8; 8]>,
    early_tests: Option<bool>,
    exports: Option<ExportKinds>,
}

const fn wave(value: u32, wave32_bit: u32) -> u8 {
    if value & (1 << wave32_bit) == 0 { 64 } else { 32 }
}

fn pixel_pairs(layout: Layout, list: u64, count: u8, read: &Read<'_>) -> HeaderPairs {
    if count == 0 || list & 3 != 0 || !layout.contains(list, usize::from(count) * 8) {
        return HeaderPairs::default();
    }
    let mut pairs = [Pair::Missing; PS_PAIRS.len()];
    for index in 0..u64::from(count) {
        let offset = index * 8;
        let Some(reg) = bytes(read, list, offset).map(u32::from_le_bytes) else {
            // An unreadable ID could be a conflicting definition of any member.
            return HeaderPairs::default();
        };
        if let Some(index) = PS_PAIRS.iter().position(|&id| id == reg) {
            pairs[index].see(bytes(read, list, offset + 4).map(u32::from_le_bytes));
        }
    }
    let [control, address, colors, exports, z] = pairs.map(Pair::get);
    HeaderPairs {
        wave: control.map(|value| wave(value, 15)),
        input_address: address,
        color_formats: colors.and_then(|value| {
            let formats = std::array::from_fn(|slot| ((value >> (4 * slot)) & 0xf) as u8);
            formats.iter().all(|&format| format <= 9).then_some(formats)
        }),
        early_tests: exports.map(|value| value & (1 << 12) != 0),
        exports: exports.zip(z).and_then(|(flags, z)| ExportKinds::decode(flags, z)),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Semantics {
    words: [u32; MAX_SEMANTICS],
    count: u8,
}

impl Semantics {
    fn read(layout: Layout, ptr: u64, count: u32, read: &Read<'_>) -> Option<Self> {
        let count = count as usize;
        if count > MAX_SEMANTICS {
            return None;
        }
        let mut raw = [0; MAX_SEMANTICS * 4];
        let len = count * 4;
        if len != 0 {
            if ptr & 3 != 0 || !layout.contains(ptr, len) {
                return None;
            }
            read(ptr, &mut raw[..len])?;
        }
        Some(Self { words: std::array::from_fn(|i| word(&raw, i * 4)), count: count as u8 })
    }

    fn entries(&self) -> &[u32] {
        &self.words[..usize::from(self.count)]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Interpolant {
    location: Option<u8>,
    default_value: u8,
    flat: bool,
    halves: u8,
    high_default: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Interpolation {
    slots: [Interpolant; MAX_SEMANTICS],
    count: u8,
}

fn interpolation(vertex: Semantics, pixel: Semantics) -> Interpolation {
    let mut slots = [Interpolant::default(); MAX_SEMANTICS];
    for (&input, slot) in pixel.entries().iter().zip(&mut slots) {
        let output = vertex.entries().iter().find(|&&output| output & 0xff == input & 0xff);
        let halves = ((input >> 20) & 3) as u8;
        let high_missing = halves & 2 != 0 && output.is_none_or(|&v| v & (1 << 21) == 0);
        *slot = Interpolant {
            location: output.map(|&v| ((v >> 8) & 0x1f) as u8),
            default_value: ((input >> 28) & 3) as u8,
            flat: input & ((1 << 22) | (1 << 24)) != 0,
            halves,
            high_default: high_missing.then_some(((input >> 30) & 3) as u8),
        };
    }
    Interpolation { slots, count: pixel.count }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UserRange {
    start: u16,
    end: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Declaration {
    layout: Layout,
    user_range: Option<UserRange>,
    modifier: Option<u64>,
    semantics: Option<Semantics>,
    pairs: HeaderPairs,
}

impl Declaration {
    fn read(layout: Layout, data: &[u8; HEADER_BYTES], read: &Read<'_>) -> Self {
        let specials = address(data, 0x28);
        let specials_valid = half(data, 0x58) == 0x30 && layout.contains(specials, 0x30);
        let user_range = if specials_valid {
            bytes::<4>(read, specials, 0x14).and_then(|raw| {
                let start = half(&raw, 0);
                let end = half(&raw, 2);
                (start <= end && end <= 32).then_some(UserRange { start, end })
            })
        } else {
            None
        };
        let mut declaration = Self {
            layout, user_range, modifier: None, semantics: None, pairs: HeaderPairs::default(),
        };
        match layout.stage {
            VERTEX => {
                declaration.semantics = Semantics::read(
                    layout, address(data, 0x38), u32::from(half(data, 0x56)), read,
                );
                if specials_valid {
                    declaration.modifier = bytes(read, specials, 0x18).map(u64::from_le_bytes);
                    declaration.pairs.wave = bytes::<8>(read, specials, 8).and_then(|pair| {
                        (word(&pair, 0) == VS_WAVE).then(|| wave(word(&pair, 4), 22))
                    });
                }
            }
            PIXEL => {
                declaration.semantics = Semantics::read(
                    layout, address(data, 0x30), word(data, 0x50), read,
                );
                declaration.pairs = pixel_pairs(layout, address(data, 0x18), data[0x5b], read);
            }
            _ => {}
        }
        declaration
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct PacketHeader {
    pub(in crate::gpu::native_pass) entry: u64,
    pub(in crate::gpu::native_pass) root_user: u64,
    pub(in crate::gpu::native_pass) pair_count: u8,
    pub(in crate::gpu::native_pass) pairs_matched: u8,
    pub(in crate::gpu::native_pass) hash: u64,
    pub(in crate::gpu::native_pass) complete: bool,
    pub(in crate::gpu::native_pass) instance: Option<u32>,
    pub(in crate::gpu::native_pass) wave: Option<u8>,
    pub(in crate::gpu::native_pass) inputs: Option<u32>,
    pub(in crate::gpu::native_pass) colors: Option<[u8; 8]>,
    pub(in crate::gpu::native_pass) early: Option<bool>,
    /// The end of the header's declared user range (the stage's user data dword count, served as
    /// `spec.*.user_sgprs`), already in the header hash, plus one so the field takes no more room
    /// than a byte (`Run` is size-checked): read it with `user_end()`. None when the range was not read.
    pub(in crate::gpu::native_pass) user_end_plus_one: Option<std::num::NonZeroU8>,
}

impl PacketHeader {
    /// The declared user range end: the stage's user data dword count.
    pub(in crate::gpu::native_pass) fn user_end(&self) -> Option<u8> {
        self.user_end_plus_one.map(|end| end.get() - 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum PacketHeaderError { Copy, Layout, Stage }

pub(in crate::gpu::native_pass) fn packet_header(
    header: u64, stage: u8, read_header: &Read<'_>, read: &Read<'_>,
) -> Result<PacketHeader, PacketHeaderError> {
    let (layout, data) = packet_layout(header, stage, read_header)?;
    Ok(decode_packet_header(layout, &data, read))
}

fn packet_layout(header: u64, stage: u8, read: &Read<'_>) -> Result<(Layout, [u8; HEADER_BYTES]), PacketHeaderError> {
    let data = bytes::<HEADER_BYTES>(read, header, 0).ok_or(PacketHeaderError::Copy)?;
    let layout = Layout::decode(header, &data).ok_or(PacketHeaderError::Layout)?;
    if layout.stage != stage { return Err(PacketHeaderError::Stage); }
    Ok((layout, data))
}

pub(in crate::gpu::native_pass) fn packet_header_snapshot(
    header: u64, stage: u8, read_header: &Read<'_>, read: &Read<'_>, bulk: &Read<'_>,
) -> Result<PacketHeader, PacketHeaderError> {
    let (layout, data) = packet_layout(header, stage, read_header)?;
    let specials = address(&data, 0x28);
    let list = address(&data, 0x18);
    let list_len = usize::from(data[0x5b]) * 8;
    let specials_data = (layout.contains(specials, 0x30) && half(&data, 0x58) == 0x30)
        .then(|| bytes::<0x30>(bulk, specials, 0)).flatten();
    let mut pairs = [0; PACKET_PAIR_LIMIT * 8];
    let pairs_data = if stage == PIXEL && list_len != 0 && list & 3 == 0 && layout.contains(list, list_len) {
        bulk(list, &mut pairs[..list_len]).map(|()| &pairs[..list_len])
    } else { None };
    // The decoder still requests and hashes the same slices in the same
    // order. If a wider read fails, retry only the original slices.
    let snapshot_read = |at: u64, out: &mut [u8]| {
        let from = |base, data: &[u8]| {
            let offset = usize::try_from(at.checked_sub(base)?).ok()?;
            Some(offset..offset.checked_add(out.len())?).filter(|range| range.end <= data.len())
        };
        if let Some(source) = specials_data.as_ref().and_then(|data| from(specials, data).map(|r| &data[r]))
            .or_else(|| pairs_data.and_then(|data| from(list, data).map(|r| &data[r])))
        {
            out.copy_from_slice(source);
            Some(())
        } else { read(at, out) }
    };
    Ok(decode_packet_header(layout, &data, &snapshot_read))
}

fn decode_packet_header(layout: Layout, data: &[u8; HEADER_BYTES], read: &Read<'_>) -> PacketHeader {
    let stage = layout.stage;
    let hash = Cell::new(data.chunks_exact(4).fold(crate::gpu::BUFFER_HASH_SEED,
        |hash, word| crate::gpu::fold_buffer_hash(hash, u32::from_le_bytes(word.try_into().unwrap()))));
    let complete = Cell::new(true);
    let pairs_matched = Cell::new(0u8);
    let list = address(data, 0x18);
    let pair_bytes = u64::from(data[0x5b]) * 8;
    let checked = |at: u64, out: &mut [u8]| {
        if stage == PIXEL && out.len() == 4
            && at.checked_sub(list).is_some_and(|offset| offset < pair_bytes && offset % 8 == 4)
        {
            pairs_matched.set(pairs_matched.get().saturating_add(1));
        }
        if read(at, out).is_none() {
            complete.set(false);
            return None;
        }
        hash.set(out.iter().fold(hash.get(), |hash, &byte| crate::gpu::fold_buffer_hash(hash, u32::from(byte))));
        Some(())
    };
    let declaration = Declaration::read(layout, data, &checked);
    let instance = if stage == VERTEX {
        let specials = address(data, 0x28);
        if specials == 0 { Some(0) } else if layout.contains(specials, 0x30) {
            bytes::<10>(&checked, specials, 0x16).map(|data| {
                let end = half(&data, 0);
                let modifier = address(&data, 2);
                if modifier & (1 << 20) != 0 && (1..=32).contains(&end) { 0x8c + u32::from(end) - 1 } else { 0 }
            })
        } else { None }
    } else { None };
    let pairs = declaration.pairs;
    let required_fields = pairs.wave.is_some() && if stage == VERTEX {
        instance.is_some()
    } else {
        pairs.input_address.is_some() && pairs.color_formats.is_some()
            && pairs.early_tests.is_some() && pairs.exports.is_some()
    };
    let complete = complete.get() && declaration.user_range.is_some()
        && declaration.semantics.is_some() && required_fields;
    PacketHeader {
        entry: layout.entry, root_user: address(data, 8),
        pair_count: if stage == PIXEL { data[0x5b] } else { 0 }, pairs_matched: pairs_matched.get(),
        hash: hash.get(), complete, instance, wave: pairs.wave,
        inputs: pairs.input_address, colors: pairs.color_formats, early: pairs.early_tests,
        user_end_plus_one: declaration.user_range.and_then(|range| std::num::NonZeroU8::new(range.end as u8 + 1)),
    }
}

// The title's decoder at +1d0a820. A readable absence compares as zero.
fn instance_location(modifier: u64) -> u32 {
    if modifier & 0x14 == 4 { 0x8c + ((modifier >> 19) & 0x1f) as u32 } else { 0 }
}

const CREATE: u32 = 0xb8ee04;
const CREATE_ARGS: u32 = 0xb8edfe;
const CREATED: u32 = 0xb8ee0d;
const FREE: u32 = 0xb8ef00;
const BIND: u32 = 0x914200;
const VERTEX_ONLY: u32 = 0x914280;
const SLOT_UPDATE: u32 = 0x1d0cc32;
const ISSUE_SELECTION: u32 = 0x1d10b90;

const fn trace(reason: &'static str, next_rva: u32) -> TraceId {
    TraceId { reason, next_rva }
}

const HEADER_READ: TraceId = trace("shader_header_layout_unreadable", CREATED);
const BIND_READ: TraceId = trace("shader_bind_read_failed", BIND);
const SLOT_INHERITED: TraceId = trace("shader_slot_generation_unproved", SLOT_UPDATE);
const GENERATION: TraceId = trace("shader_header_generation_changed", CREATE);
const REMAPPED: TraceId = trace("shader_header_mapping_lifetime", CREATE);
const RETIRED: TraceId = trace("shader_header_retired", FREE);
const ISSUE_UNSEEN: TraceId = trace("shader_issue_selection_unobserved", ISSUE_SELECTION);
const ALTERNATE_SLOT: TraceId = trace("shader_alternate_slot_generation_unproved", ISSUE_SELECTION);
const SPECIALS_READ: TraceId = trace("shader_specials_unreadable", CREATED);

const WAYS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ticket {
    header: u64,
    epoch: u64,
    mapping: u64,
    generation: u64,
    loss: u64,
    way: u8,
}

#[derive(Clone, Copy)]
struct Creation {
    header: u64,
    wrapper: u64,
    code: u64,
    bundle: u64,
    frame: u64,
    epoch: u64,
    mapping: u64,
    start: u64,
}

#[derive(Clone, Copy)]
struct Registration {
    ticket: Ticket,
    creation: Creation,
    declaration: Option<Result<(Declaration, ProgramOrigin), TraceId>>,
}

struct Bucket {
    claimed: AtomicBool,
    entries: UnsafeCell<[Option<Registration>; WAYS]>,
    live: [AtomicU64; WAYS],
}

// Entries are only accessed by the single successful claim. Live tickets
// use separate atomic words and can be checked without claiming the bucket.
unsafe impl Sync for Bucket {}

struct BucketClaim<'a>(&'a AtomicBool);
impl Drop for BucketClaim<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Bucket {
    const fn new() -> Self {
        Self {
            claimed: AtomicBool::new(false),
            entries: UnsafeCell::new([None; WAYS]),
            live: [const { AtomicU64::new(0) }; WAYS],
        }
    }

    fn update<R>(&self, run: impl FnOnce(&mut [Option<Registration>; WAYS]) -> R) -> Option<R> {
        self.claimed.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).ok()?;
        let _claim = BucketClaim(&self.claimed);
        Some(run(unsafe { &mut *self.entries.get() }))
    }
}

struct Registry<const N: usize> {
    buckets: Box<[Bucket]>,
    occupied: AtomicU64,
    sequence: AtomicU64,
    loss: AtomicU64,
}

// Powers of two. Eight ways permit bounded collisions, even when a large
// bundle registers many adjacent 256-byte-aligned headers.
const BUCKETS: usize = 8192;
pub(super) const REGISTRATION_CAPACITY: usize = BUCKETS * WAYS;
static REGISTRY: std::sync::OnceLock<Registry<BUCKETS>> = std::sync::OnceLock::new();

pub(super) fn memory_usage() -> super::super::memory::Usage {
    REGISTRY.get().map_or_else(Default::default, |registry| super::super::memory::Usage::new(
        registry.occupied.load(Ordering::Relaxed) as usize, size_of_val(&*registry.buckets),
    ))
}

fn registry() -> &'static Registry<BUCKETS> {
    REGISTRY.get().expect("shader registry installed")
}

impl<const N: usize> Registry<N> {
    fn new() -> Self {
        Self {
            buckets: (0..N).map(|_| Bucket::new()).collect(),
            occupied: AtomicU64::new(0),
            sequence: AtomicU64::new(1),
            loss: AtomicU64::new(0),
        }
    }

    fn bucket(&self, header: u64) -> &Bucket {
        let key = (header >> 8).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        &self.buckets[(key >> (64 - N.ilog2())) as usize]
    }

    fn invalidate(&self) {
        self.loss.fetch_add(1, Ordering::AcqRel);
    }

    fn begin(&self, creation: Creation, displaced: impl FnOnce()) -> Result<Ticket, Loss> {
        let bucket = self.bucket(creation.header);
        bucket.update(|entries| {
            let prior = entries.iter().position(|entry| {
                entry.is_some_and(|entry| entry.ticket.header == creation.header)
            });
            if prior.is_some_and(|i| entries[i].unwrap().ticket.epoch > creation.epoch) {
                return Err(Loss::Generation);
            }
            let loss = self.loss.load(Ordering::Acquire);
            let way = prior.or_else(|| entries.iter().position(|entry| {
                entry.is_none_or(|entry| entry.ticket.epoch < creation.epoch
                    || (entry.ticket.epoch == creation.epoch
                        && (entry.ticket.loss != loss || entry.ticket.mapping != creation.mapping)))
            })).or_else(|| entries.iter().position(|entry| {
                entry.is_some_and(|entry| entry.declaration == Some(Err(RETIRED)))
            })).ok_or(Loss::Full)?;
            if entries[way].is_some_and(|entry| entry.declaration.is_some_and(|value| value.is_ok())) {
                self.occupied.fetch_sub(1, Ordering::Relaxed);
                displaced();
            }
            let ticket = Ticket {
                header: creation.header, epoch: creation.epoch, mapping: creation.mapping,
                loss, way: way as u8,
                generation: self.sequence.fetch_add(1, Ordering::Relaxed),
            };
            bucket.live[way].store(0, Ordering::Release);
            entries[way] = Some(Registration { ticket, creation, declaration: None });
            Ok(ticket)
        }).unwrap_or_else(|| {
            self.invalidate();
            Err(Loss::Busy)
        })
    }

    fn publish(
        &self, ticket: Ticket, value: Result<(Declaration, ProgramOrigin), TraceId>, registered: impl FnOnce(),
    ) -> Result<(), Loss> {
        let bucket = self.bucket(ticket.header);
        let way = usize::from(ticket.way);
        bucket.update(|entries| {
            let entry = entries[way].as_mut().filter(|entry| {
                entry.ticket == ticket && entry.declaration.is_none()
                    && self.loss.load(Ordering::Acquire) == ticket.loss
            }).ok_or(Loss::Generation)?;
            entry.declaration = Some(value);
            if value.is_ok() {
                self.occupied.fetch_add(1, Ordering::Relaxed);
                registered();
            }
            bucket.live[way].store(ticket.generation, Ordering::Release);
            Ok(())
        }).unwrap_or(Err(Loss::Busy))
    }

    fn lookup(
        &self, header: u64, wrapper: Option<u64>, epoch: u64, mapping: u64,
    ) -> Result<(Ticket, Declaration, ProgramOrigin), TraceId> {
        self.bucket(header).update(|entries| {
            let entry = entries.iter().flatten().find(|entry| {
                entry.ticket.header == header
            }).ok_or(TraceId { next_rva: CREATE, ..UNKNOWN_SINCE_ENABLE })?;
            if entry.ticket.epoch != REGISTRATION_GENERATION || !sites::registration_reaches(epoch) {
                sites::registration_stale();
                return Err(GENERATION);
            }
            if entry.ticket.mapping != mapping {
                sites::registration_remap();
                return Err(REMAPPED);
            }
            if entry.declaration == Some(Err(RETIRED)) {
                sites::registration_stale();
                return Err(RETIRED);
            }
            if entry.ticket.loss != self.loss.load(Ordering::Acquire) {
                sites::registration_stale();
                return Err(trace("shader_registry_observation_lost", CREATE));
            }
            if wrapper.is_some_and(|wrapper| entry.creation.wrapper != wrapper) {
                return Err(trace("shader_wrapper_mismatch", BIND));
            }
            let (declaration, origin) = entry.declaration.ok_or(trace("shader_create_incomplete", CREATED))??;
            Ok((entry.ticket, declaration, origin))
        }).unwrap_or(Err(trace("shader_registry_lookup_busy", BIND)))
    }

    fn current(&self, ticket: Ticket, mapping: u64) -> Result<(), TraceId> {
        if ticket.mapping != mapping {
            sites::registration_remap();
            return Err(REMAPPED);
        }
        if ticket.epoch != REGISTRATION_GENERATION
            || self.bucket(ticket.header).live[usize::from(ticket.way)].load(Ordering::Acquire) != ticket.generation
            || self.loss.load(Ordering::Acquire) != ticket.loss
        {
            sites::registration_stale();
            return Err(GENERATION);
        }
        Ok(())
    }

    /// `current` without the hooks' stale and remap counts, for a reading outside a hook.
    fn live(&self, ticket: Ticket, mapping: u64) -> Result<(), TraceId> {
        if ticket.mapping != mapping {
            return Err(REMAPPED);
        }
        if ticket.epoch != REGISTRATION_GENERATION
            || self.bucket(ticket.header).live[usize::from(ticket.way)].load(Ordering::Acquire) != ticket.generation
            || self.loss.load(Ordering::Acquire) != ticket.loss
        {
            return Err(GENERATION);
        }
        Ok(())
    }

    /// The registration of `header` with the wrapper the title registered it from, as `lookup`
    /// checks it but without a hook's epoch or counts. `None` when the reader holds no entry.
    fn identity(
        &self, header: u64, mapping: u64,
    ) -> Result<Option<(Ticket, u64, Declaration, ProgramOrigin)>, TraceId> {
        self.bucket(header).update(|entries| {
            let Some(entry) = entries.iter().flatten().find(|entry| entry.ticket.header == header) else {
                return Ok(None);
            };
            if entry.ticket.epoch != REGISTRATION_GENERATION {
                return Err(GENERATION);
            }
            if entry.ticket.mapping != mapping {
                return Err(REMAPPED);
            }
            if entry.declaration == Some(Err(RETIRED)) {
                return Err(RETIRED);
            }
            if entry.ticket.loss != self.loss.load(Ordering::Acquire) {
                return Err(trace("shader_registry_observation_lost", CREATE));
            }
            let (declaration, origin) = entry.declaration.ok_or(trace("shader_create_incomplete", CREATED))??;
            Ok(Some((entry.ticket, entry.creation.wrapper, declaration, origin)))
        }).unwrap_or(Err(trace("shader_registry_lookup_busy", BIND)))
    }

    fn discard(
        &self, header: u64, epoch: u64, matches_owner: impl Fn(Creation) -> bool, retired: impl FnOnce(),
    ) -> Result<bool, Loss> {
        let bucket = self.bucket(header);
        bucket.update(|entries| {
            if let Some((way, entry)) = entries.iter_mut().enumerate().find(|(_, entry)| {
                entry.is_some_and(|entry| {
                    entry.ticket.header == header && entry.ticket.epoch == epoch
                        && entry.declaration != Some(Err(RETIRED)) && matches_owner(entry.creation)
                })
            }) {
                bucket.live[way].store(0, Ordering::Release);
                if entry.as_ref().is_some_and(|entry| entry.declaration.is_some_and(|value| value.is_ok())) {
                    self.occupied.fetch_sub(1, Ordering::Relaxed);
                    retired();
                }
                entry.as_mut().unwrap().declaration = Some(Err(RETIRED));
                true
            } else {
                false
            }
        }).ok_or(Loss::Busy)
    }
}

thread_local! {
    static PENDING: Cell<Option<(Creation, Ticket)>> = const { Cell::new(None) };
    static SLOT_UPDATES: Cell<[Option<(u64, u64, Ticket)>; 16]> = const { Cell::new([None; 16]) };
    static SELECTION: Cell<Option<(u64, u64, u64, Ticket, u64)>> = const { Cell::new(None) };
}

fn stamp(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    PENDING.set(None);
    let frame = args.gpr(5);
    let creation = Creation {
        start: crate::gpu::flightrec::now(),
        // The displaced moves put R12 and R13 into RSI and RDX for +b8ee04.
        header: args.gpr(12), wrapper: args.gpr(7), code: args.gpr(13), frame, epoch: args.epoch,
        mapping: capture.mapping(),
        // The loader saves its bundle object here at +b8ed88.
        bundle: frame.checked_sub(0x48).and_then(|at| capture.read(at))
            .map(u64::from_le_bytes).unwrap_or(0),
    };
    if creation.bundle == 0 || creation.header == 0 || creation.wrapper == 0 || creation.code == 0 {
        registry().invalidate();
        return Err(Loss::MissedObservation.into());
    }
    let ticket = registry().begin(creation, sites::remove_registration_entry)?;
    PENDING.set(Some((creation, ticket)));
    Ok(())
}

fn registered(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let Some((creation, ticket)) = PENDING.take().filter(|(creation, _)| {
        creation.header == args.gpr(12) && creation.frame == args.gpr(5)
            && creation.epoch == args.epoch && creation.mapping == capture.mapping()
    }) else {
        // Capture can start while the call is in progress. The unmatched
        // header stays unknown. Keep receipts for other headers in this arm.
        return match registry().discard(args.gpr(12), args.epoch, |_| true, sites::remove_registration_entry) {
            Ok(false) => Ok(()),
            Ok(true) => Err(CaptureFailure { state_invalidated: true, ..Loss::MissedObservation.into() }),
            Err(why) => {
                registry().invalidate();
                Err(why.into())
            }
        };
    };
    let checked = || {
        let output = u64::from_le_bytes(capture.read(creation.wrapper)?);
        if output != ticket.header {
            return None;
        }
        let data = capture.read(ticket.header)?;
        let layout = Layout::decode(ticket.header, &data)?;
        // R15D is the header extent actually copied by this loader.
        if layout.entry != creation.code || u64::from(layout.header_size) > args.gpr(15) {
            return None;
        }
        Some(Declaration::read(layout, &data, &|at, out| capture.copy(at, out)))
    };
    let origin = ProgramOrigin {
        header: ticket.header, from: creation.start, through: crate::gpu::flightrec::now(),
    };
    let decoded = checked().map(|declaration| (declaration, origin)).ok_or(HEADER_READ);
    let _insert = PhaseTimer::start(Phase::ShaderInsert, args.epoch);
    registry().publish(ticket, decoded, || args.registered(1, true))?;
    Ok(())
}

fn retire_bundle(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let bundle = args.gpr(7);
    let retire = || {
        let bounds = capture.read::<16>(bundle.checked_add(0x60)?).filter(|_| bundle != 0)?;
        let mut wrapper = address(&bounds, 0);
        let end = address(&bounds, 8);
        let len = end.checked_sub(wrapper)?;
        if len & 0xf != 0 || len > 4096 * 16 {
            return None;
        }
        while wrapper < end {
            let header = u64::from_le_bytes(capture.read(wrapper)?);
            if header != 0 {
                registry().discard(header, args.epoch, |owner| {
                    owner.bundle == bundle && owner.wrapper == wrapper
                }, sites::remove_registration_entry).ok()?;
            }
            wrapper += 16;
        }
        Some(())
    };
    if retire().is_none() {
        registry().invalidate();
        return Err(Loss::MissedObservation.into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bound {
    ticket: Ticket,
    origin: ProgramOrigin,
    entry: u64,
    size: u32,
    user_range: Option<UserRange>,
    modifier: Option<u64>,
    pairs: HeaderPairs,
}

type Binding = FieldState<Option<Bound>>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct State {
    vertex: Binding,
    pixel: Binding,
    interpolation: Option<Interpolation>,
    selected: FieldState<()>,
    bind_at: u64,
}

super::state::version_fields!(
    vertex: Binding,
    pixel: Binding,
    interpolation: Option<Interpolation>,
    selected: FieldState<()>,
    bind_at: u64,
);

const CB_STAGES: u64 = 0x38;
const STRIDE: u64 = 0x70;
const PRIMARY_SLOT: u8 = 2;
const PIXEL_SLOT: u8 = 1;
const SELECTOR: u64 = CB_STAGES + 0x1a8;

fn load_stage(capture: &Capture<State>, epoch: u64, wrapper: u64, stage: u8) -> (Binding, Option<Semantics>) {
    let load = || {
        let header = u64::from_le_bytes(capture.read(wrapper).ok_or(BIND_READ)?);
        if header == 0 {
            return Ok(None);
        }
        let (ticket, declaration, origin) = {
            let _lookup = PhaseTimer::start(Phase::ShaderBindMiss, epoch);
            registry().lookup(header, Some(wrapper), epoch, capture.mapping())?
        };
        let data = capture.read(header).ok_or(HEADER_READ)?;
        let layout = Layout::decode(header, &data).ok_or(HEADER_READ)?;
        if layout.stage != stage {
            return Err(trace("shader_stage_kind_mismatch", BIND));
        }
        registry().current(ticket, crate::mem::MAP_GEN.load(Ordering::Acquire))?;
        if layout != declaration.layout {
            return Err(GENERATION);
        }
        Ok(Some((Bound {
            ticket, origin, entry: layout.entry, size: layout.size, user_range: declaration.user_range,
            modifier: declaration.modifier, pairs: declaration.pairs,
        }, declaration.semantics)))
    };
    match load() {
        Ok(Some((stage, semantics))) => (FieldState::Read(Some(stage)), semantics),
        Ok(None) => (FieldState::Read(None), None),
        Err(why) => (FieldState::Unreadable(why), None),
    }
}

fn cache_hit(read: &Read<'_>, encoder: u64, vertex: u64, pixel: u64) -> Option<bool> {
    let flags = bytes::<7>(read, encoder, 8)?;
    if flags[0] & 1 != 0 || flags[6] & 2 != 0 {
        return Some(false);
    }
    let cached = bytes::<16>(read, encoder, 0x1b0)?;
    Some(address(&cached, 0) == pixel && address(&cached, 8) == vertex)
}

fn slot_header(read: &Read<'_>, cb: u64, slot: u8) -> Option<u64> {
    bytes(read, cb, CB_STAGES + u64::from(slot) * STRIDE).map(u64::from_le_bytes)
}

pub(in crate::gpu::native_pass) fn spot_programs(
    cb: u64, ptr: &dyn Fn(u64) -> Option<u64>, byte: impl FnOnce(u64) -> Option<u8>,
) -> [Option<u64>; 2] {
    let entry = |slot: u8| {
        let header = ptr(cb + CB_STAGES + u64::from(slot) * STRIDE)?;
        if header == 0 { Some(0) } else { ptr(header + 0x10) }
    };
    [byte(cb + SELECTOR).and_then(|selector| entry(selector | PRIMARY_SLOT)), entry(PIXEL_SLOT)]
}

fn rebind(before: Option<u64>, prior: Binding, next: Binding) -> Binding {
    match next {
        // The slot update itself skips equal header pointers. A new lifetime
        // at the same address needs proof of a write rather than that equality.
        FieldState::Read(Some(next)) if before == Some(next.ticket.header) => match prior {
            FieldState::Read(Some(prior)) if prior.ticket == next.ticket => FieldState::Read(Some(prior)),
            _ => FieldState::Unreadable(SLOT_INHERITED),
        },
        FieldState::Read(Some(_)) if before.is_none() => FieldState::Unreadable(BIND_READ),
        _ => next,
    }
}

fn confirm(binding: Binding, header: Option<u64>) -> Binding {
    match (binding, header) {
        (FieldState::Read(bound), read) if read != Some(bound.map_or(0, |b| b.ticket.header)) => {
            FieldState::Unreadable(SLOT_INHERITED)
        }
        (FieldState::Unseen, Some(0)) => FieldState::Read(None),
        (FieldState::Unseen, Some(_)) => {
            FieldState::Unreadable(TraceId { next_rva: CREATE, ..UNKNOWN_SINCE_ENABLE })
        }
        (FieldState::Unseen, None) => FieldState::Unreadable(BIND_READ),
        _ => binding,
    }
}

fn select_primary(read: &Read<'_>, cb: u64) -> FieldState<()> {
    match bytes::<1>(read, cb, SELECTOR) {
        Some([selector]) if selector | 2 == PRIMARY_SLOT => FieldState::Read(()),
        Some(_) => FieldState::Unreadable(ALTERNATE_SLOT),
        None => FieldState::Unreadable(ISSUE_UNSEEN),
    }
}

fn bind(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let (encoder, vertex, pixel) = (args.gpr(7), args.gpr(6), args.gpr(2));
    let vertex_only = args.site == u64::from(VERTEX_ONLY);
    let read = |at, out: &mut [u8]| capture.copy(at, out);
    let hit = if vertex_only { Some(false) } else { cache_hit(&read, encoder, vertex, pixel) };
    let cb = bytes(&read, encoder, 0).map(u64::from_le_bytes).unwrap_or(0);
    let old_vertex = (cb != 0).then(|| slot_header(&read, cb, PRIMARY_SLOT)).flatten();
    let old_pixel = (cb != 0 && !vertex_only).then(|| slot_header(&read, cb, PIXEL_SLOT)).flatten();
    match hit {
        None => capture.apply(encoder, |s, sequence| {
            *s = State {
                vertex: FieldState::Unreadable(BIND_READ), pixel: FieldState::Unreadable(BIND_READ),
                bind_at: sequence, ..State::default()
            };
        }),
        Some(true) => {
            let selected = select_primary(&read, cb);
            capture.apply(encoder, |s, sequence| {
                // A hit never reads either wrapper. Preserve effective null
                // PS, even when the outer cache still has an old PS wrapper.
                let vs = confirm(s.vertex, old_vertex);
                let ps = confirm(s.pixel, old_pixel);
                if vs != s.vertex || ps != s.pixel {
                    s.interpolation = None;
                }
                s.vertex = vs;
                s.pixel = ps;
                s.selected = selected;
                s.bind_at = sequence;
            })
        }
        Some(false) => {
            let (vs, outputs) = load_stage(capture, args.epoch, vertex, VERTEX);
            let (ps, inputs) = if vertex_only { (FieldState::Read(None), None) } else {
                load_stage(capture, args.epoch, pixel, PIXEL)
            };
            capture.apply(encoder, |s, sequence| {
                let vertex = rebind(old_vertex, s.vertex, vs);
                let pixel = rebind(old_pixel, s.pixel, ps);
                let interpolation = match (vertex, pixel) {
                    (FieldState::Read(Some(_)), FieldState::Read(Some(_))) => {
                        outputs.zip(inputs).map(|(vs, ps)| interpolation(vs, ps))
                    }
                    _ => None,
                };
                *s = State {
                    vertex, pixel, interpolation,
                    // +1d0ed60 installs slot 2 and clears slot 3 for this pair.
                    selected: FieldState::Read(()), bind_at: sequence,
                };
            })
        }
    }
}

pub(super) fn take_modifier(epoch: u64, cb: u64, mapping: u64) -> Option<u64> {
    SELECTION.take().and_then(|(selected_epoch, selected_cb, selected_mapping, ticket, value)| {
        (selected_cb == cb && selected_mapping == mapping && selected_epoch == epoch
            && registry().current(ticket, mapping).is_ok()).then_some(value)
    })
}

fn slot_index(slot: u64) -> usize {
    ((slot >> 4) as usize) % 16
}

fn slot_update(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let slot = args.gpr(3);
    let header = args.gpr(14);
    let ticket = registry().lookup(header, None, args.epoch, capture.mapping()).ok().map(|(ticket, _, _)| ticket);
    let mut slots = SLOT_UPDATES.get();
    slots[slot_index(slot)] = ticket.map(|ticket| (args.epoch, slot, ticket));
    SLOT_UPDATES.set(slots);
    Ok(())
}

fn issue_selection(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    SELECTION.set(None);
    let selection = || {
        let ret = u64::from_le_bytes(capture.read(args.entry_rsp()?)?);
        if ret.checked_sub(crate::jobidle::image_base()) != Some(0xad8f08) {
            return None;
        }
        let slot = args.gpr(0);
        let cb = args.gpr(3).checked_sub(CB_STAGES)?;
        let header = u64::from_le_bytes(capture.read(slot)?);
        let (saved_epoch, saved_slot, ticket) = SLOT_UPDATES.get()[slot_index(slot)]?;
        if saved_epoch != args.epoch || saved_slot != slot || ticket.header != header
            || registry().current(ticket, capture.mapping()).is_err()
        {
            return None;
        }
        let specials = u64::from_le_bytes(capture.read(header.checked_add(0x28)?)?);
        let modifier = u64::from_le_bytes(capture.read(specials.checked_add(0x18)?)?);
        Some((args.epoch, cb, capture.mapping(), ticket, modifier))
    };
    SELECTION.set(selection());
    Ok(())
}

const fn fingerprint(rva: u32, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva: rva as u64, len, hash }
}

const fn hook(
    rva: u32, len: usize, hash: u64,
    handler: fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>,
) -> ReaderSite<State> {
    ReaderSite {
        code: fingerprint(rva, len, hash),
        abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
        handler,
    }
}

pub(super) const SITES: &[ReaderSite<State>] = &[
    // The patcher replays bytes without relocating relative calls. Hook the
    // final two argument moves into the create call instead.
    hook(CREATE_ARGS, 6, 0x24bbb25c7dee1f67, stamp),
    hook(CREATED, 7, 0x25f7c451254f429f, registered),
    hook(FREE, 5, 0x0c3a1f7669bc43c3, retire_bundle),
    hook(BIND, 6, 0x82d75a35aabe38aa, bind),
    hook(VERTEX_ONLY, 6, 0x82d75b35aabe3a5d, bind),
    hook(SLOT_UPDATE, 6, 0xa2a1eef510af3339, slot_update),
    ReaderSite {
        code: fingerprint(ISSUE_SELECTION, 7, 0x0ecf3a41a7380345),
        abi: Abi { xmm: 0, prologue_stack_bytes: 24 },
        handler: issue_selection,
    },
];

pub(super) const CALLERS: &[Fingerprint] = &[
    fingerprint(0xb8ed80, 14, 0x670c2c203bf8dcac), // loader frame's bundle local
    fingerprint(0xb8edcf, 95, 0xebcd7690d59facac), // H, create ABI and success branch
    fingerprint(FREE, 57, 0x9a3a10c7131be44a), // wrapper bounds and release
    fingerprint(BIND, 125, 0x5ff942dd5bdbbf91),
    fingerprint(VERTEX_ONLY, 62, 0xdfeadae2baf502f4),
    fingerprint(0xa84de0, 79, 0xc0ba30eccd8c0ff6), // game binds within a material run
    fingerprint(0x1d0ed60, 75, 0x84a08392e67e0ae3), // slots 1, 2 and 3
    fingerprint(0x1d0cbf0, 72, 0xa45e1911bf0e2480), // same-address slot skip
    fingerprint(0x1d0f040, 10, 0x89d79db05199e749), // title's slot selector
    fingerprint(0x1d10b70, 49, 0xa1c6aee6195f7c5b), // selected modifier source
    fingerprint(0x1d0a820, 25, 0xeee2fed87b65659a), // start-instance slot rule
    fingerprint(0xad8f00, 22, 0x7c556152545c744e), // family modifier-to-issue call
];

// The group uses statically initialized storage.
pub(super) fn install() {
    REGISTRY.get_or_init(Registry::new);
}

pub(super) fn capture(
    site: &ReaderSite<State>, args: &HookArgs<'_>, capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

const fn leaf(name: &'static str, next_rva: u32, lower: LowerLeaf) -> Field {
    Field { name, source: Source::Title, slot: None, face: None, next_rva, lower, resolve: None }
}

const fn missing(name: &'static str, next_rva: u32, witness: &'static str) -> Field {
    leaf(name, next_rva, LowerLeaf::Missing(witness))
}

const fn header_field(name: &'static str) -> Field {
    Field {
        source: Source::HeaderPair,
        ..missing(name, CREATED, "shader_header_pair_same_origin")
    }
}

pub(super) const FIELDS: &[Field] = &[
    missing("stage.vertex", BIND, "no_vertex_stage_receipt"),
    missing("stage.pixel", BIND, "no_pixel_stage_receipt"),
    missing("stage.vertex.size", CREATED, "no_vertex_extent_receipt"),
    missing("stage.pixel.size", CREATED, "no_pixel_extent_receipt"),
    missing("spec.vertex", CREATED, "no_vertex_specialization_receipt"),
    missing("spec.pixel", CREATED, "no_pixel_specialization_receipt"),
    missing("spec.vertex.user_sgprs", CREATED, "no_vertex_user_range_receipt"),
    missing("spec.pixel.user_sgprs", CREATED, "no_pixel_user_range_receipt"),
    missing("spec.pixel.interpolation", BIND, "no_paired_semantics_receipt"),
    missing("argument.modifier", ISSUE_SELECTION, "no_argument_modifier_receipt"),
    leaf("argument.instance_location", ISSUE_SELECTION, LowerLeaf::InstanceLocation),
    header_field("spec.vertex.wave_size"),
    header_field("spec.pixel.wave_size"),
    header_field("spec.pixel.input_address"),
    header_field("spec.pixel.color_export_formats"),
    header_field("spec.pixel.early_tests"),
];

fn unreadable(reason: &'static str, site: u32) -> FieldState<Value> {
    FieldState::Unreadable(trace(reason, site))
}

fn header_pair(bound: Bound, stage: ShaderStage, input: Option<HeaderInput>) -> FieldState<Value> {
    input.map_or_else(
        || unreadable("shader_header_pair_not_readable", CREATED),
        |input| FieldState::Read(Value::HeaderPair { stage, origin: bound.origin, input }),
    )
}

pub(super) fn project(
    field: &Field, state: Option<&State>, member: &FrozenMember<'_>,
) -> FieldState<Value> {
    let name = field.name;
    let argument = matches!(name, "argument.modifier" | "argument.instance_location");
    if argument && let Some(modifier) = member.shader_modifier {
        return FieldState::Read(if name == "argument.modifier" {
            Value::U64(modifier)
        } else {
            Value::U32(instance_location(modifier))
        });
    }
    let optional_reason = |trace: TraceId| {
        if argument && matches!(trace.next_rva, SLOT_UPDATE | ISSUE_SELECTION)
            && super::optional_site_disabled(u64::from(trace.next_rva))
        {
            unreadable("optional_site_disabled", trace.next_rva)
        } else {
            FieldState::Unreadable(trace)
        }
    };
    let Some(state) = state else { return FieldState::Unseen };
    let pixel = name.starts_with("stage.pixel") || name.starts_with("spec.pixel");
    let stage = if pixel { ShaderStage::Pixel } else { ShaderStage::Vertex };
    let binding = if pixel { state.pixel } else { state.vertex };
    let bound = match binding {
        FieldState::Read(Some(bound)) => {
            if let Err(why) = registry().current(bound.ticket, crate::mem::MAP_GEN.load(Ordering::Acquire)) {
                return FieldState::Unreadable(why);
            }
            bound
        }
        FieldState::Read(None) if name == "stage.pixel" => return FieldState::Read(Value::Stage(None)),
        FieldState::Read(None) => return unreadable("no_bound_shader_stage", field.next_rva),
        FieldState::Unreadable(why) => return optional_reason(why),
        _ => return FieldState::Unseen,
    };
    if !pixel {
        // Between the material setter and issue, this child sets root,
        // index and stencil state. No slot selection is changed there.
        // A pre-walk binding needs its own issue-side receipt.
        if state.bind_at <= member.entry.sequence {
            return optional_reason(ISSUE_UNSEEN);
        }
        match state.selected {
            FieldState::Read(()) => {}
            FieldState::Unreadable(why) => return optional_reason(why),
            _ => return optional_reason(ISSUE_UNSEEN),
        }
    }
    match name {
        "stage.vertex" | "stage.pixel" => FieldState::Read(Value::ShaderStage { stage, header: bound.ticket.header, entry: bound.entry }),
        "stage.vertex.size" | "stage.pixel.size" => FieldState::Read(Value::U32(bound.size)),
        "spec.vertex" | "spec.pixel" => unreadable("shader_resource_versions_unproved", 0x9819d0),
        "spec.vertex.user_sgprs" | "spec.pixel.user_sgprs" => bound.user_range
            .map_or(FieldState::Unreadable(SPECIALS_READ), |range| FieldState::Read(Value::U32(u32::from(range.end)))),
        "spec.pixel.interpolation" => {
            let proved_vertex = state.bind_at > member.entry.sequence
                && matches!(state.selected, FieldState::Read(()))
                && matches!(state.vertex, FieldState::Read(Some(v)) if registry().current(v.ticket, crate::mem::MAP_GEN.load(Ordering::Acquire)).is_ok());
            match state.interpolation.filter(|_| proved_vertex) {
                Some(value) => FieldState::Read(Value::Interpolation(value)),
                None => unreadable("shader_semantic_pair_unproved", BIND),
            }
        }
        "argument.modifier" => bound.modifier.map_or(FieldState::Unreadable(SPECIALS_READ), |modifier| {
            FieldState::Read(Value::U64(modifier))
        }),
        "argument.instance_location" => bound.modifier.map_or(
            FieldState::Unreadable(SPECIALS_READ),
            |modifier| FieldState::Read(Value::U32(instance_location(modifier))),
        ),
        "spec.vertex.wave_size" | "spec.pixel.wave_size" =>
            header_pair(bound, stage, bound.pairs.wave.map(HeaderInput::WaveSize)),
        "spec.pixel.input_address" =>
            header_pair(bound, stage, bound.pairs.input_address.map(HeaderInput::InputAddress)),
        "spec.pixel.color_export_formats" =>
            header_pair(bound, stage, bound.pairs.color_formats.map(HeaderInput::ColorExportFormats)),
        "spec.pixel.early_tests" => header_pair(bound, stage, bound.pairs.early_tests.zip(bound.pairs.exports)
            .map(|(enabled, exports)| HeaderInput::EarlyTests { enabled, exports })),
        _ => unreadable("shader_field_unrecognized", field.next_rva),
    }
}

/// A bound stage's registration: the wrapper the title registered its header from, that
/// registration's origin, and the content identity stamped once for that header generation.
pub(in crate::gpu::native_pass) type StageRegistration = (u64, ProgramOrigin, Result<u64, TraceId>);

const ENTRY_DIFFERS: TraceId = trace("shader_entry_differs_from_registration", BIND);
const KIND_DIFFERS: TraceId = trace("shader_stage_kind_mismatch", BIND);

/// A content identity stamped for one live header generation.
#[derive(Clone, Copy)]
struct Stamp {
    ticket: Ticket,
    kind: u8,
    entry: u64,
    wrapper: u64,
    origin: ProgramOrigin,
    content: u64,
}

const STAMPS: usize = 64;

struct Stamps {
    held: Vec<Stamp>,
    next: usize,
}

impl Stamps {
    const fn new() -> Self {
        Self { held: Vec::new(), next: 0 }
    }

    /// Keeps `stamp` in place of any earlier generation of its header, else in a free or the oldest slot.
    fn keep(&mut self, stamp: Stamp) {
        if let Some(prior) = self.held.iter_mut().find(|held| held.ticket.header == stamp.ticket.header) {
            *prior = stamp;
        } else if self.held.len() < STAMPS {
            self.held.push(stamp);
        } else {
            self.held[self.next] = stamp;
            self.next = (self.next + 1) % STAMPS;
        }
    }
}

thread_local! {
    static STAMPED: RefCell<Stamps> = const { RefCell::new(Stamps::new()) };
}

/// The registration of a bound stage of `header` and `entry`. A stamp of a live generation is
/// read without claiming its bucket; otherwise the registration is looked up once and `content`
/// gives its content identity, which is kept only when read. `None` when the reader holds no
/// registration of `header`.
fn registered_in<const N: usize>(
    registry: &Registry<N>, stamps: &mut Stamps, stage: ShaderStage, header: u64, entry: u64, mapping: u64,
    content: impl FnOnce(u8) -> Result<u64, TraceId>,
) -> Option<Result<StageRegistration, TraceId>> {
    let kind = if stage == ShaderStage::Pixel { PIXEL } else { VERTEX };
    if let Some(stamp) = stamps.held.iter().find(|stamp| stamp.ticket.header == header && stamp.kind == kind && stamp.entry == entry)
        && registry.live(stamp.ticket, mapping).is_ok()
    {
        return Some(Ok((stamp.wrapper, stamp.origin, Ok(stamp.content))));
    }
    let (ticket, wrapper, declaration, origin) = match registry.identity(header, mapping) {
        Ok(Some(found)) => found,
        Ok(None) => return None,
        Err(why) => return Some(Err(why)),
    };
    if declaration.layout.stage != kind {
        return Some(Err(KIND_DIFFERS));
    }
    if declaration.layout.entry != entry {
        return Some(Err(ENTRY_DIFFERS));
    }
    if let Err(why) = registry.live(ticket, mapping) {
        return Some(Err(why));
    }
    let content = content(kind);
    if let Ok(content) = content {
        stamps.keep(Stamp { ticket, kind, entry, wrapper, origin, content });
    }
    Some(Ok((wrapper, origin, content)))
}

impl ShaderStage {
    /// This stage's registration for the bound `header` and `entry` under the current mapping.
    /// `content` reads the content identity for the registered stage kind on the first sight of
    /// a header generation.
    pub(in crate::gpu::native_pass) fn registration(
        self, header: u64, entry: u64, content: impl FnOnce(u8) -> Result<u64, TraceId>,
    ) -> Option<Result<StageRegistration, TraceId>> {
        let registry = REGISTRY.get()?;
        let mapping = crate::mem::MAP_GEN.load(Ordering::Acquire);
        STAMPED.with_borrow_mut(|stamps| registered_in(registry, stamps, self, header, entry, mapping, content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: u64 = 0x3000;
    const A: u64 = 0x2e00;
    const SPECIALS: usize = 0x60;
    const CX: usize = 0x100;
    const SEMANTICS: usize = 0xa0;
    const SH: u64 = H + 0x180;
    const MATERIAL_PS: usize = 17_629;
    const MATERIAL_VS: usize = 17_629;
    const MATERIAL_CS: usize = 885;
    const EARLY_PS: usize = 465;
    const OTHER_RECORDS: usize = 11_631;

    struct Header([u8; 0x200]);

    impl Header {
        fn new(stage: u8) -> Self {
            let mut h = Self([0; 0x200]);
            h.put(0, 0x3433_3231);
            h.put(4, 0x18);
            h.ptr(0x10, A);
            h.ptr(0x18, H + CX as u64);
            h.ptr(0x20, SH);
            h.ptr(0x28, H + SPECIALS as u64);
            h.put(0x40, 0x200);
            h.put(0x44, 0x180);
            h.0[0x58] = 0x30;
            h.0[0x5a] = stage;
            h.0[0x5c] = 2;
            h.0[SPECIALS + 0x16] = if stage == VERTEX { 3 } else { 2 };
            if stage == VERTEX {
                h.put(SPECIALS + 8, VS_WAVE);
                h.ptr(SPECIALS + 0x18, 0x4010_0004);
            }
            h
        }

        fn put(&mut self, at: usize, word: u32) {
            self.0[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }

        fn ptr(&mut self, at: usize, value: u64) {
            self.0[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }

        fn cx(&mut self, pairs: &[(u32, u32)]) {
            self.0[0x5b] = pairs.len() as u8;
            for (i, &(reg, value)) in pairs.iter().enumerate() {
                self.put(CX + 8 * i, reg);
                self.put(CX + 8 * i + 4, value);
            }
        }

        fn pixel(early: bool, colors: u32) -> Self {
            let mut h = Self::new(PIXEL);
            h.cx(&[
                (Z_FORMAT, 0), (COLOR_FORMAT, colors), (0x1b3, 0xabad1dea),
                (PS_INPUT_ADDR, 0x102), (PS_WAVE, 0), (0x1b8, 0xabad1dea),
                (EXPORT_CONTROL, u32::from(early) << 12), (0x8f, 0xabad1dea),
                (0x310, 0xabad1dea),
            ]);
            h
        }

        fn decode(&self) -> Option<Declaration> {
            let fixed = self.0[..HEADER_BYTES].try_into().unwrap();
            let layout = Layout::decode(H, fixed)?;
            Some(Declaration::read(layout, fixed, &|at, out| {
                let lo = usize::try_from(at.checked_sub(H)?).ok()?;
                let hi = lo.checked_add(out.len())?;
                assert!(hi <= (SH - H) as usize, "attempt to read the SH list or code");
                if (CX..CX + usize::from(self.0[0x5b]) * 8).contains(&lo) && (lo - CX) % 8 == 4 {
                    assert!(PS_PAIRS.contains(&word(&self.0, lo - 4)), "unapproved CX value");
                }
                out.copy_from_slice(self.0.get(lo..hi)?);
                Some(())
            }))
        }
    }

    #[test]
    fn packet_header_snapshots_preserve_the_decoder_and_partial_reads() {
        for stage in [VERTEX, PIXEL] {
            for count in [0, 1, 10, u8::MAX] {
                let original = Header::pixel(false, 0);
                let fixed = if stage == PIXEL { Header::pixel(false, 0) } else { Header::new(stage) };
                let mut data = fixed.0.to_vec();
                data.resize(0x1200, 0);
                let list = 0x300;
                data[0x18..0x20].copy_from_slice(&(H + list as u64).to_le_bytes());
                data[0x40..0x44].copy_from_slice(&0x1200u32.to_le_bytes());
                data[0x5b] = count;
                for (i, pair) in data[list..list + usize::from(count) * 8].chunks_exact_mut(8).enumerate() {
                    if i < 9 { pair.copy_from_slice(&original.0[CX + i * 8..CX + (i + 1) * 8]); }
                }
                for unreadable in [None, Some(SPECIALS + 0x14), Some(list + 4), Some(list + 20)] {
                    let read = |at: u64, out: &mut [u8]| {
                        let offset = usize::try_from(at.checked_sub(H)?).ok()?;
                        let range = offset..offset.checked_add(out.len())?;
                        if unreadable.is_some_and(|address| range.contains(&address)) { return None; }
                        out.copy_from_slice(data.get(range)?);
                        Some(())
                    };
                    assert_eq!(packet_header_snapshot(H, stage, &read, &read, &read),
                        packet_header(H, stage, &read, &read));
                }
            }
        }
    }

    #[test]
    fn round_11_review_shader_content_requires_complete_reads() {
        let fixture = Header::pixel(false, 0);
        let decode = |unmapped| {
            let read = |at: u64, out: &mut [u8]| {
                let lo = usize::try_from(at.checked_sub(H)?).ok()?;
                if Some(lo) == unmapped { return None; }
                out.copy_from_slice(fixture.0.get(lo..lo.checked_add(out.len())?)?);
                Some(())
            };
            packet_header(H, PIXEL, &read, &read).unwrap()
        };
        let complete = decode(None);
        let partial = decode(Some(CX + 4));
        assert!(complete.complete);
        assert!(!partial.complete);
        assert_eq!(partial.wave, complete.wave);

        let mut outside = fixture;
        outside.ptr(0x28, SH);
        let read = |at: u64, out: &mut [u8]| {
            let lo = usize::try_from(at.checked_sub(H)?).ok()?;
            out.copy_from_slice(outside.0.get(lo..lo.checked_add(out.len())?)?);
            Some(())
        };
        let header = packet_header(H, PIXEL, &read, &read).unwrap();
        assert!(!header.complete);
        assert_eq!(packet_header(H, PIXEL, &|_, _| None, &read).unwrap_err(), PacketHeaderError::Copy);
        assert_eq!(packet_header(H, VERTEX, &read, &read).unwrap_err(), PacketHeaderError::Stage);
        let bad_layout = |_: u64, out: &mut [u8]| { out.fill(0); Some(()) };
        assert_eq!(packet_header(H, PIXEL, &bad_layout, &read).unwrap_err(), PacketHeaderError::Layout);
    }

    #[test]
    fn the_packet_header_carries_the_declared_user_end() {
        let decode = |fixture: &Header, stage, unmapped: Option<usize>| {
            let read = |at: u64, out: &mut [u8]| {
                let lo = usize::try_from(at.checked_sub(H)?).ok()?;
                if unmapped.is_some_and(|bad| (lo..lo + out.len()).contains(&bad)) { return None; }
                out.copy_from_slice(fixture.0.get(lo..lo.checked_add(out.len())?)?);
                Some(())
            };
            packet_header(H, stage, &read, &read).unwrap()
        };
        assert_eq!(decode(&Header::new(VERTEX), VERTEX, None).user_end(), Some(3));
        assert_eq!(decode(&Header::pixel(false, 0), PIXEL, None).user_end(), Some(2));
        // The range is read with the specials: unreadable, it is absent and the header incomplete.
        let unread = decode(&Header::new(VERTEX), VERTEX, Some(SPECIALS + 0x16));
        assert_eq!((unread.user_end(), unread.complete), (None, false));
    }

    #[test]
    fn trace_5b_material_fixtures_and_census_totals() {
        // TRACE-5B gives the material stage counts and the early-PS split.
        // The particle/engine population has no per-selector histogram.
        assert_eq!(MATERIAL_PS + MATERIAL_VS + MATERIAL_CS, 36_143);
        assert_eq!(MATERIAL_PS + MATERIAL_VS + MATERIAL_CS + OTHER_RECORDS, 47_774);
        assert_eq!(HEADER_PAIR_GROUPS, 5);
        assert_eq!(HEADER_PAIR_REGISTERS, [0x2d5, 0x1b6, 0x1b4, 0x1c5, 0x203, 0x1c4]);
        let mut early_count = 0;
        for i in 0..MATERIAL_PS {
            let formats = [0x4, 0x41111, 0x94, 0x441111, 0x0];
            let color = formats[i % formats.len()];
            let ps = Header::pixel(i < EARLY_PS, color).decode().unwrap();
            assert_eq!(ps.layout.entry, A);
            assert_eq!(ps.pairs.wave, Some(64));
            assert_eq!(ps.pairs.input_address, Some(0x102));
            let packed = ps.pairs.color_formats.unwrap().into_iter().enumerate()
                .fold(0, |word, (slot, format)| word | (u32::from(format) << (4 * slot)));
            assert_eq!(packed, color);
            early_count += usize::from(ps.pairs.early_tests.unwrap());
        }
        assert_eq!(early_count, EARLY_PS);
        let vs = Header::new(VERTEX).decode().unwrap();
        assert_eq!(vs.pairs.wave, Some(64));
        assert_eq!(instance_location(vs.modifier.unwrap()), 0x8e);
        assert_eq!(Header::new(0).decode().unwrap().pairs, HeaderPairs::default());
    }

    #[test]
    fn exact_wave_and_export_bits_and_invalid_selectors() {
        let mut ps = Header::new(PIXEL);
        ps.cx(&[
            (PS_WAVE, (1 << 14) | (1 << 16)), (PS_INPUT_ADDR, 0x8020),
            (COLOR_FORMAT, 0x9876_5432), (EXPORT_CONTROL, (1 << 11) | (1 << 13)),
            (Z_FORMAT, 0x90),
        ]);
        let decoded = ps.decode().unwrap().pairs;
        assert_eq!(decoded.wave, Some(64));
        assert_eq!(decoded.color_formats, Some([2, 3, 4, 5, 6, 7, 8, 9]));
        assert_eq!(decoded.early_tests, Some(false));
        assert_eq!(decoded.exports.unwrap().z_format, 0);
        ps.put(CX + 4, 1 << 15);
        ps.put(CX + 8 * 3 + 4, 0x1187);
        ps.put(CX + 8 * 4 + 4, 9);
        let decoded = ps.decode().unwrap().pairs;
        assert_eq!(decoded.wave, Some(32));
        assert_eq!(decoded.early_tests, Some(true));
        assert_eq!(decoded.exports, Some(ExportKinds {
            depth: true, stencil_test: true, stencil_op: true,
            coverage_to_mask: true, sample_mask: true, z_format: 9,
        }));
        ps.put(CX + 8 * 4 + 4, 0xa);
        assert_eq!(ps.decode().unwrap().pairs.exports, None);
        let mut vs = Header::new(VERTEX);
        vs.put(SPECIALS + 12, (1 << 21) | (1 << 23));
        assert_eq!(vs.decode().unwrap().pairs.wave, Some(64));
        vs.put(SPECIALS + 12, 1 << 22);
        assert_eq!(vs.decode().unwrap().pairs.wave, Some(32));
        vs.put(SPECIALS + 8, 0x2d6);
        assert_eq!(vs.decode().unwrap().pairs.wave, None);
    }

    #[test]
    fn missing_and_conflicting_pairs_are_not_readable() {
        let mut ps = Header::new(PIXEL);
        ps.cx(&[(PS_WAVE, 0), (PS_WAVE, 1 << 15), (COLOR_FORMAT, 0xf)]);
        assert_eq!(ps.decode().unwrap().pairs, HeaderPairs::default());
        ps.cx(&[(PS_WAVE, 0), (PS_WAVE, 0)]);
        assert_eq!(ps.decode().unwrap().pairs.wave, Some(64));
        ps.0[0x5b] = u8::MAX;
        assert_eq!(ps.decode().unwrap().pairs, HeaderPairs::default());
        ps.0[0x5b] = 2;
        ps.ptr(0x18, SH);
        assert_eq!(ps.decode().unwrap().pairs, HeaderPairs::default());
        ps.ptr(0x10, A + 0x100);
        assert!(ps.decode().is_none());
    }

    #[test]
    fn instance_uses_the_title_slot_and_distinguishes_absence() {
        let mut vs = Header::new(VERTEX);
        vs.ptr(SPECIALS + 0x18, (7 << 19) | 4);
        assert_eq!(vs.decode().unwrap().modifier.map(instance_location), Some(0x93));
        vs.ptr(SPECIALS + 0x18, (7 << 19) | 0x14);
        assert_eq!(vs.decode().unwrap().modifier.map(instance_location), Some(0));
        vs.ptr(0x28, 0);
        assert_eq!(vs.decode().unwrap().modifier.map(instance_location), None);
    }

    #[test]
    fn interpolation_changes_with_the_vertex_partner() {
        let mut ps = Header::pixel(false, 0);
        ps.put(0x50, 1);
        ps.ptr(0x30, H + SEMANTICS as u64);
        ps.put(SEMANTICS, 17 | (2 << 20) | (1 << 24) | (1 << 28) | (3 << 30));
        let mut vs = Header::new(VERTEX);
        vs.0[0x56] = 1;
        vs.ptr(0x38, H + SEMANTICS as u64);
        vs.put(SEMANTICS, 17 | (6 << 8) | (2 << 20));
        let ps = ps.decode().unwrap().semantics.unwrap();
        let first = interpolation(vs.decode().unwrap().semantics.unwrap(), ps);
        assert_eq!(first.slots[0], Interpolant {
            location: Some(6), default_value: 1, flat: true, halves: 2, high_default: None,
        });
        vs.put(SEMANTICS, 17 | (11 << 8));
        let second = interpolation(vs.decode().unwrap().semantics.unwrap(), ps);
        assert_eq!(second.slots[0].location, Some(11));
        assert_eq!(second.slots[0].high_default, Some(3));
        vs.put(SEMANTICS, 18 | (11 << 8));
        let missing = interpolation(vs.decode().unwrap().semantics.unwrap(), ps);
        assert_eq!(missing.slots[0].location, None);
        assert_eq!(missing.slots[0].default_value, 1);
    }

    const ORIGIN: ProgramOrigin = ProgramOrigin { header: H, from: 1, through: 2 };

    fn creation(epoch: u64) -> Creation {
        Creation { header: H, wrapper: 0x8000, code: A, bundle: 0x9000, frame: 0xa000, epoch, mapping: 7, start: 1 }
    }

    fn bound(ticket: Ticket, declaration: Declaration) -> Bound {
        Bound {
            ticket, origin: ORIGIN, entry: declaration.layout.entry, size: declaration.layout.size,
            user_range: declaration.user_range, modifier: declaration.modifier, pairs: declaration.pairs,
        }
    }

    #[test]
    fn recreation_retires_only_the_matching_generation() {
        let book = Registry::<4>::new();
        let first = creation(REGISTRATION_GENERATION);
        let old = book.begin(first, || {}).unwrap();
        assert_eq!(book.occupied.load(Ordering::Relaxed), 0);
        let original = Header::new(VERTEX).decode().unwrap();
        assert_eq!(book.lookup(H, Some(first.wrapper), 1, 7).unwrap_err().reason, "shader_create_incomplete");
        book.publish(old, Ok((original, ORIGIN)), || {}).unwrap();
        assert!(book.current(old, 7).is_ok());
        assert_eq!(book.lookup(H, Some(first.wrapper), 1, 7).unwrap(), (old, original, ORIGIN));
        assert_eq!(book.lookup(H, Some(first.wrapper), 2, 7).unwrap(), (old, original, ORIGIN));
        assert_eq!(book.lookup(H, Some(first.wrapper), 2, 8).unwrap_err(), REMAPPED);
        let other = book.begin(Creation { header: H + 0x100, wrapper: first.wrapper + 16, ..first }, || {}).unwrap();
        book.publish(other, Err(HEADER_READ), || panic!("failed decode is not registered")).unwrap();
        assert_eq!(book.occupied.load(Ordering::Relaxed), 1);
        assert!(!book.discard(H, REGISTRATION_GENERATION, |owner| owner.bundle == first.bundle + 16, || {}).unwrap());
        assert!(book.current(old, 7).is_ok());
        assert!(book.discard(H, REGISTRATION_GENERATION, |owner| owner.wrapper == first.wrapper && owner.bundle == first.bundle, || {}).unwrap());
        assert!(book.current(old, 7).is_err());
        assert!(book.current(other, 7).is_ok());
        assert_eq!(book.lookup(H, Some(first.wrapper), 2, 7).unwrap_err(), RETIRED);

        let new = book.begin(first, || {}).unwrap();
        let mut header = Header::new(VERTEX);
        header.ptr(SPECIALS + 0x18, (7 << 19) | 4);
        let updated = header.decode().unwrap();
        assert_ne!(old.generation, new.generation);
        assert_eq!(book.publish(old, Ok((original, ORIGIN)), || {}), Err(Loss::Generation));
        book.publish(new, Ok((updated, ORIGIN)), || {}).unwrap();
        assert_eq!(book.lookup(H, Some(first.wrapper), 1, 7).unwrap(), (new, updated, ORIGIN));
        assert_eq!(
            rebind(Some(H), FieldState::Read(Some(bound(old, original))), FieldState::Read(Some(bound(new, updated)))),
            FieldState::Unreadable(SLOT_INHERITED),
        );
        assert!(book.current(new, 7).is_ok());
        assert!(book.current(old, 7).is_err());
        assert!(book.current(other, 7).is_ok());
    }

    #[test]
    fn cache_hit_does_not_resurrect_a_pixel_stage_after_vertex_only() {
        let mut data = [0; 0x1c0];
        let (vertex_wrapper, stale_pixel_wrapper) = (0x8000u64, 0x8010u64);
        data[0x1b0..0x1b8].copy_from_slice(&stale_pixel_wrapper.to_le_bytes());
        data[0x1b8..0x1c0].copy_from_slice(&vertex_wrapper.to_le_bytes());
        let read = |at: u64, out: &mut [u8]| {
            let start = usize::try_from(at.checked_sub(0x1000)?).ok()?;
            let end = start.checked_add(out.len())?;
            out.copy_from_slice(data.get(start..end)?);
            Some(())
        };
        assert_eq!(cache_hit(&read, 0x1000, vertex_wrapper, stale_pixel_wrapper), Some(true));
        let null_ps = rebind(None, FieldState::Unseen, FieldState::Read(None));
        assert_eq!(confirm(null_ps, Some(0)), FieldState::Read(None));
        assert_eq!(confirm(null_ps, Some(H)), FieldState::Unreadable(SLOT_INHERITED));
        assert_eq!(confirm(null_ps, None), FieldState::Unreadable(SLOT_INHERITED));
        assert_eq!(confirm(FieldState::Unseen, Some(0)), FieldState::Read(None));
        assert_eq!(confirm(FieldState::Unseen, Some(H)),
            FieldState::Unreadable(TraceId { next_rva: CREATE, ..UNKNOWN_SINCE_ENABLE }));
    }

    #[test]
    fn primary_selection_needs_a_read_and_distinguishes_alternate_slot() {
        let read = |selected| move |at: u64, out: &mut [u8]| {
            assert_eq!(at, 0x1000 + SELECTOR);
            out.copy_from_slice(&[selected]);
            Some(())
        };
        assert_eq!(select_primary(&read(0), 0x1000), FieldState::Read(()));
        assert_eq!(select_primary(&read(1), 0x1000), FieldState::Unreadable(ALTERNATE_SLOT));
        assert_eq!(select_primary(&|_, _| None, 0x1000), FieldState::Unreadable(ISSUE_UNSEEN));
    }

    #[test]
    fn displaced_spans_use_whole_replayable_instructions() {
        fn check(image: &mut [u8], length: usize) -> Result<(), String> {
            let end = image.len() as u64;
            let patcher = crate::patch::Patcher {
                image, base: 0x10000, tls_slot_disp: 0, tramp_base: 0x20000,
                tramp: &mut [], tramp_used: 0, hook_allocator: None, native_arena: None,
            };
            patcher.preflight_hook_span(0, length, &[(0, end)])
        }
        let mut rejected_call = [0xe8, 0x27, 0xb7, 0x17, 0x01];
        assert_eq!(check(&mut rejected_call, 5).unwrap_err(),
            "displaced instructions are RIP-relative or change control flow");
        let snippets: [&[u8]; 7] = [
            &[0x4c, 0x89, 0xe6, 0x4c, 0x89, 0xea],
            &[0x41, 0x81, 0xc7, 0xff, 0, 0, 0],
            &[0x55, 0x48, 0x89, 0xe5, 0x53],
            &[0x55, 0x48, 0x89, 0xe5, 0x41, 0x57],
            &[0x55, 0x48, 0x89, 0xe5, 0x41, 0x56],
            &[0x0f, 0xb7, 0x40, 0x14, 0x29, 0xc1],
            &[0x48, 0x8b, 0, 0x48, 0x8b, 0x40, 0x28],
        ];
        for (site, bytes) in SITES.iter().map(|site| site.code).zip(snippets)
        {
            assert_eq!(crate::titlefix::fnv1a(bytes), site.hash);
            assert_eq!(check(&mut bytes.to_vec(), site.len), Ok(()));
        }
    }

    #[test]
    fn a_bound_stage_takes_its_registered_wrapper_and_one_content_stamp_per_generation() {
        let book = Registry::<4>::new();
        let first = creation(REGISTRATION_GENERATION);
        let declaration = Header::new(VERTEX).decode().unwrap();
        let entry = declaration.layout.entry;
        let mut stamps = Stamps::new();
        let mut read = |stage, entry, mapping, content: &dyn Fn(u8) -> Result<u64, TraceId>| {
            registered_in(&book, &mut stamps, stage, H, entry, mapping, content)
        };
        // A header the reader never saw has no registration to give.
        assert_eq!(registered_in(&book, &mut Stamps::new(), ShaderStage::Vertex, H, entry, 7, |_| Ok(1)), None);
        let ticket = book.begin(first, || {}).unwrap();
        assert_eq!(read(ShaderStage::Vertex, entry, 7, &|_| Ok(1)).unwrap().unwrap_err().reason, "shader_create_incomplete");
        book.publish(ticket, Ok((declaration, ORIGIN)), || {}).unwrap();

        // A store miss keeps its own reason and is not stamped.
        let miss = trace("store_registration_absent", CREATE);
        assert_eq!(read(ShaderStage::Vertex, entry, 7, &|_| Err(miss)), Some(Ok((first.wrapper, ORIGIN, Err(miss)))));
        let calls = Cell::new(0);
        let content = |kind: u8| {
            calls.set(calls.get() + 1);
            assert_eq!(kind, VERTEX);
            Ok(0x51)
        };
        assert_eq!(read(ShaderStage::Vertex, entry, 7, &content), Some(Ok((first.wrapper, ORIGIN, Ok(0x51)))));
        assert_eq!(read(ShaderStage::Vertex, entry, 7, &content), Some(Ok((first.wrapper, ORIGIN, Ok(0x51)))));
        assert_eq!(calls.get(), 1);

        // Another stage kind, another entry or another mapping is not this registration.
        assert_eq!(read(ShaderStage::Pixel, entry, 7, &content), Some(Err(KIND_DIFFERS)));
        assert_eq!(read(ShaderStage::Vertex, entry + 0x100, 7, &content), Some(Err(ENTRY_DIFFERS)));
        assert_eq!(read(ShaderStage::Vertex, entry, 8, &content), Some(Err(REMAPPED)));
        // A retired generation's stamp is not reused.
        assert!(book.discard(H, REGISTRATION_GENERATION, |owner| owner.wrapper == first.wrapper, || {}).unwrap());
        assert_eq!(read(ShaderStage::Vertex, entry, 7, &content), Some(Err(RETIRED)));
        // A new generation of the header from another wrapper is stamped again.
        let moved = Creation { wrapper: first.wrapper + 16, ..first };
        let next = book.begin(moved, || {}).unwrap();
        let origin = ProgramOrigin { from: 3, through: 4, ..ORIGIN };
        book.publish(next, Ok((declaration, origin)), || {}).unwrap();
        assert_eq!(read(ShaderStage::Vertex, entry, 7, &content), Some(Ok((moved.wrapper, origin, Ok(0x51)))));
        assert_eq!(calls.get(), 2);
        assert_eq!(stamps.held.len(), 1);
    }

    #[test]
    fn early_tests_decode_the_pixel_export_pairs_or_nothing() {
        let Some(HeaderInput::EarlyTests { enabled, exports }) = HeaderInput::early_tests((1 << 12) | (1 << 8) | 1, 3) else {
            panic!("a whole export pair decodes");
        };
        assert!(enabled && exports.depth && exports.sample_mask && !exports.stencil_test);
        assert_eq!(exports.z_format, 3);
        // A depth export with no Z format is not a pair the title can hold.
        assert_eq!(HeaderInput::early_tests(1, 0), None);
        assert_eq!(HeaderInput::early_tests(0, 10), None);
    }
}
