//! Native recorder shared by the observation lanes.

pub(crate) mod visibility;

use std::cell::{Cell, UnsafeCell};
use std::collections::BTreeMap;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use windows_sys::Win32::System::Performance::QueryPerformanceCounter;

pub(crate) mod report;
pub(crate) mod lower;
pub(super) mod execution;
pub(super) mod timing;
mod population;
pub(super) mod sync;
pub(super) mod signature;
pub(crate) mod upper;
pub(crate) mod probe;
pub(crate) mod watch;
pub(crate) mod span;

pub(crate) mod group {
    pub(crate) const UPPER: u32 = 1;
    pub(crate) const CALLERS: u32 = 2;
    pub(crate) const TRANSLATION: u32 = 4;
    pub(crate) const VISIBILITY: u32 = 8;
    pub(crate) const RESOURCES: u32 = 16;
    pub(crate) const HISTORY: u32 = 32;
    pub(crate) const LOWER: u32 = 64;
    pub(crate) const BURST: u32 = 128;
    pub(crate) const ENTRY_PROBE: u32 = 256;
    pub(crate) const PACKET_PROBE: u32 = 512;
    pub(crate) const PRODUCERS: u32 = UPPER | CALLERS | TRANSLATION | VISIBILITY | RESOURCES | HISTORY | LOWER;
    const NORMAL: u32 = (PRODUCERS & !CALLERS) | BURST;
    pub(crate) const ALL: u32 = PRODUCERS | BURST | ENTRY_PROBE | PACKET_PROBE;

    pub(crate) const fn valid(mask: u64) -> bool {
        mask & !(ALL as u64) == 0
    }

    pub(crate) const fn effective(level: u64, mask: u64) -> u32 {
        if level == 0 || !valid(mask) {
            0
        } else if mask == 0 {
            NORMAL
        } else {
            mask as u32
        }
    }

}

#[derive(Clone, Copy)]
pub(crate) struct Condition {
    pub(crate) label: &'static str,
    pub(crate) level: u64,
    pub(crate) mask: u64,
    pub(crate) quiet: bool,
}

impl Condition {
    const fn off(label: &'static str) -> Self {
        Self { label, level: 0, mask: 0, quiet: false }
    }

    const fn quiet(label: &'static str) -> Self {
        Self { quiet: true, ..Self::off(label) }
    }

    const fn probe(label: &'static str, bit: u32) -> Self {
        Self { label, level: 1, mask: bit as u64, quiet: false }
    }

    const fn normal(label: &'static str, level: u64) -> Self {
        Self { label, level, ..Self::off(label) }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Series {
    #[default]
    Undecided = 0,
    Normal = 1,
    Diagnostic = 2,
    EntryCoverage = 3,
    PacketDiagnostic = 4,
}

impl Series {
    pub(crate) const fn entries(self) -> &'static [Condition] {
        match self {
            Self::Undecided => &FIRST_ARM,
            Self::Normal => &NORMAL_SERIES,
            Self::Diagnostic => &DIAGNOSTIC_SERIES,
            Self::EntryCoverage => &ENTRY_SERIES,
            Self::PacketDiagnostic => &PACKET_SERIES,
        }
    }

    pub(crate) fn label_index(self, label: &str) -> Option<usize> {
        self.entries().iter().position(|c| c.label == label)
    }

    pub(crate) const fn decode(value: u64) -> Option<Self> {
        match value {
            0 => Some(Self::Undecided),
            1 => Some(Self::Normal),
            2 => Some(Self::Diagnostic),
            3 => Some(Self::EntryCoverage),
            4 => Some(Self::PacketDiagnostic),
            _ => None,
        }
    }
}

pub(crate) const fn v3_producer_selection(level: u64, mask: u64) -> u32 {
    if level == 0 { 0 } else if mask == 0 { 0x7f } else { mask as u32 & 0x7f }
}

pub(crate) const fn has_accepted_edges(version: u32) -> bool {
    matches!(version, 2 | 3 | 4)
}

pub(crate) const fn has_bounded_layout(version: u32) -> bool {
    matches!(version, 3 | 4)
}

const FIRST_ARM: [Condition; 1] = [Condition::off("A")];
const NORMAL_SERIES: [Condition; 5] = [
    Condition::off("A"), Condition::normal("O", 1), Condition::off("A2"),
    Condition::normal("S", 2), Condition::off("A3"),
];
const PACKET_SERIES: [Condition; 3] = [
    Condition::off("A"), Condition::probe("K", group::PACKET_PROBE), Condition::off("A2"),
];
const ENTRY_SERIES: [Condition; 7] = [
    Condition::off("X"), Condition::probe("E", group::ENTRY_PROBE),
    NORMAL_SERIES[0], NORMAL_SERIES[1], NORMAL_SERIES[2], NORMAL_SERIES[3], NORMAL_SERIES[4],
];
const DIAGNOSTIC_SERIES: [Condition; 18] = [
    Condition::off("A"), Condition::probe("C", group::CALLERS),
    Condition::off("A2"), Condition::probe("U", group::UPPER),
    Condition::off("A3"), Condition::probe("P", group::TRANSLATION),
    Condition::off("A4"), Condition::probe("V", group::VISIBILITY),
    Condition::off("A5"), Condition::probe("R", group::RESOURCES),
    Condition::off("A6"), Condition::probe("H", group::HISTORY),
    Condition::off("A7"), Condition::probe("L", group::LOWER),
    Condition::off("A8"), Condition::quiet("Q0"),
    Condition::probe("B", group::BURST), Condition::quiet("Q1"),
];

const SIGNATURE_INPUTS: u32 = 1 << 10;
pub(crate) const ISOLATED: u32 = 1 << 11;
static EFFECTIVE: AtomicU32 = AtomicU32::new(0);
static BOOT_LEVEL: AtomicU64 = AtomicU64::new(0);
static CALLER_BOOT: AtomicBool = AtomicBool::new(false);
static ENTRY_BOOT: AtomicBool = AtomicBool::new(false);

pub(crate) fn initialize(boot_level: u64) {
    let mask = super::tune::native_observe_mask();
    BOOT_LEVEL.store(boot_level, Relaxed);
    CALLER_BOOT.store(boot_level != 0 && mask & u64::from(group::CALLERS) != 0, Relaxed);
    let entry = boot_level != 0 && std::env::var("DS_NATIVE_ENTRY_PROBE").ok().as_deref() == Some("1");
    ENTRY_BOOT.store(entry, Relaxed);
    if entry {
        probe::init();
    }
    update_groups(boot_level, mask);
    if boot_level != 0 {
        start_boot(boot_level);
    }
}

pub(crate) fn boot_level() -> u64 {
    BOOT_LEVEL.load(Relaxed)
}

pub(crate) fn entry_boot() -> bool {
    ENTRY_BOOT.load(Relaxed)
}

pub(crate) fn caller_boot() -> bool {
    CALLER_BOOT.load(Relaxed)
}

#[inline(always)]
pub(crate) fn diagnosing_callers() -> bool {
    enabled(group::CALLERS) && detail()
}

#[inline(always)]
pub(crate) fn level() -> u64 {
    // The loader initializes this word before starting the title.
    unsafe { (*super::tune::native_observe_word()).load(Relaxed) }
}

fn update_groups(level: u64, mask: u64) {
    let mut effective = if boot_level() == 0 { 0 } else { group::effective(level, mask) };
    if !caller_boot() {
        effective &= !group::CALLERS;
    }
    let signatures = if level == 2 && effective & group::LOWER != 0 { SIGNATURE_INPUTS } else { 0 };
    let isolated = if effective != 0 && mask != 0 { ISOLATED } else { 0 };
    execution::set_member_gate(effective & group::LOWER != 0, isolated != 0);
    EFFECTIVE.store(effective | signatures | isolated, Relaxed);
    probe::callers_enabled(effective & group::CALLERS != 0);
}

#[inline(always)]
pub(crate) fn enabled(groups: u32) -> bool {
    EFFECTIVE.load(Relaxed) & groups != 0
}

#[inline(always)]
pub(crate) fn capture(groups: u32) -> bool {
    enabled(groups) && detail()
}

#[inline(always)]
pub(crate) fn history(groups: u32) -> bool {
    let state = EFFECTIVE.load(Relaxed);
    state & groups != 0 && (state & ISOLATED == 0 || detail())
}

#[inline(always)]
pub(crate) fn signatures() -> bool {
    // A full signature needs an admitted watched occurrence.
    capture(SIGNATURE_INPUTS) && current() != 0
}

#[inline(always)]
pub(crate) fn isolated(groups: u32) -> bool {
    let state = EFFECTIVE.load(Relaxed);
    state & ISOLATED != 0 && state & groups != 0 && detail()
}

pub(crate) fn group_word() -> u64 {
    EFFECTIVE.as_ptr() as u64
}

pub(crate) fn capture_word() -> u64 {
    DETAIL_RECORD.as_ptr() as u64
}

pub(super) fn set_mask(value: u64) -> bool {
    if !group::valid(value) || (value & u64::from(group::CALLERS) != 0 && boot_level() != 0 && !caller_boot()) {
        return false;
    }
    if let Some(control) = CONTROL.get() {
        let mut c = control.lock().unwrap();
        if value != super::tune::native_observe_mask() {
            if let Some(win) = c.window.as_mut() {
                win.invalidate_selection();
            }
            super::tune::store_native_observe_mask(value);
            update_groups(level(), value);
        }
    } else {
        super::tune::store_native_observe_mask(value);
    }
    true
}

pub(super) fn set_level(value: u64) -> bool {
    if value > 2 {
        return false;
    }
    record_level(value)
}

pub(crate) const U: u64 = u64::MAX;
pub(crate) const WIRE_VERSION: u32 = 4;
pub(crate) const ROW_BYTES: usize = 96;

#[repr(u16)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Tag {
    Flip = 1, Submit, Root, Packet, Outcome, Batch, Stage, Slot, Words,
    Class, Sync, Upper, Identity, Span, Buffer, Patch, Copy, Fiber,
    Visibility, Wait, Publish, Lifetime, Gap, Signature,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Row {
    pub tick: u64,
    pub id: u64,
    pub parent: u64,
    pub w: [u64; 8],
    pub epoch: u32,
    pub tag: u16,
    pub writer: u16,
}

const _: () = assert!(std::mem::size_of::<Row>() == ROW_BYTES);

impl Row {
    pub(crate) fn encode(self) -> [u8; ROW_BYTES] {
        let mut bytes = [0; ROW_BYTES];
        for (word, dest) in [self.tick, self.id, self.parent].into_iter().chain(self.w).zip(bytes[..88].chunks_exact_mut(8)) {
            dest.copy_from_slice(&word.to_le_bytes());
        }
        bytes[88..92].copy_from_slice(&self.epoch.to_le_bytes());
        bytes[92..94].copy_from_slice(&self.tag.to_le_bytes());
        bytes[94..96].copy_from_slice(&self.writer.to_le_bytes());
        bytes
    }

    pub(crate) fn decode(bytes: &[u8; ROW_BYTES]) -> Self {
        let word = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        Self {
            tick: word(0),
            id: word(1),
            parent: word(2),
            w: std::array::from_fn(|i| word(i + 3)),
            epoch: u32::from_le_bytes(bytes[88..92].try_into().unwrap()),
            tag: u16::from_le_bytes(bytes[92..94].try_into().unwrap()),
            writer: u16::from_le_bytes(bytes[94..96].try_into().unwrap()),
        }
    }
}

/// Version 1 wire codes. Code values are local to their field.
pub(crate) mod code {
    pub(crate) mod publication {
        // Publish publishers.
        pub(crate) const SHADER: u64 = 1;
        // A chunk's Publish row ID is its version. Its generation word is U.
        pub(crate) const TEXTURE_CHUNK: u64 = 2;
        pub(crate) const TEX_CHUNK_SITE: u64 = 0x901465;

        // Lifetime operations. Mapping generation is the range invalidation
        // sequence. For direct mappings the backing token is a physical offset.
        // Direct allocations and frees have guest base U and a physical offset.
        pub(crate) const MAPPING_CHANGE: u64 = 1;
        pub(crate) const MAPPED: u64 = 2;
        pub(crate) const UNMAPPED: u64 = 3;
        pub(crate) const UNMAPPED_FOR_REPLACEMENT: u64 = 4;
        pub(crate) const DIRECT_ALLOCATED: u64 = 5;
        pub(crate) const DIRECT_FREED: u64 = 6;

        // Driver rows record the registration table, which can change without
        // a storage operation. Resource and owner-wide removals share the
        // resource table's sequence with resource insertions.
        pub(crate) const OWNER_REGISTERED: u64 = 7;
        pub(crate) const RESOURCE_REGISTERED: u64 = 8;
        pub(crate) const RESOURCE_UNREGISTERED: u64 = 9;
        pub(crate) const OWNER_UNREGISTERED: u64 = 10;
        pub(crate) const RESOURCE_UNREGISTER_MISS: u64 = 11;

        // Words children. SHADER_INSERT: committed order, disposition, prior
        // registration (0 for none). SHADER_CREATE: object, raw stage,
        // registration, committed order, disposition. Invalid inserts add
        // the supplied code base, prior registration, and relocated address.
        pub(crate) const SHADER_INSERT: u64 = 0x0501;
        pub(crate) const SHADER_CREATE: u64 = 0x0502;
        // RESOURCE_KIND: the raw AGC driver registration kind.
        pub(crate) const RESOURCE_KIND: u64 = 0x0503;

        // Gap reasons. A failed or unregistered create supplies no ready range.
        pub(crate) const SHADER_CREATE_FAILED: u64 = 0x0501;
        pub(crate) const SHADER_STAGE_UNREGISTERED: u64 = 0x0502;
        pub(crate) const SHADER_RANGE_INVALID: u64 = 0x0503;
        pub(crate) const TEX_CHUNK_FIELDS_MISSING: u64 = 0x0504;
        pub(crate) const TEX_CHUNK_RANGE_INVALID: u64 = 0x0505;
    }

    pub(crate) mod kind {
        pub(crate) const DRAW: u64 = 0;
        pub(crate) const DISPATCH: u64 = 1;
        pub(crate) const SIDE_EFFECT: u64 = 2;
        pub(crate) const HOST_HELPER: u64 = 3;
    }

    pub(crate) mod submit {
        pub(crate) const DCB: u64 = 1;
        pub(crate) const MULTI_DCB: u64 = 2;
        pub(crate) const ACB: u64 = 3;
        pub(crate) const MULTI_ACB: u64 = 4;
        pub(crate) const REPLAY: u64 = 5;
        pub(crate) const CONTROL: u64 = 6;
    }

    pub(crate) mod words {
        pub(crate) const PIPELINE_KEY: u64 = 1;
        pub(crate) const STAGE_KEY: u64 = 2;
        pub(crate) const VIEW: u64 = 3;
        pub(crate) const DESCRIPTOR: u64 = 4;
        pub(crate) const ARGUMENTS: u64 = 5;
        pub(crate) const SITE: u64 = 6;
        pub(crate) const BOUND_SET: u64 = 7;
        pub(crate) const SAMPLER: u64 = 8;
        pub(crate) const INLINE: u64 = 9;
        pub(crate) const SITE_STACK: u64 = 0x200; // interior site RSP
        pub(crate) const CALLER_COLLECTION: u64 = 0x201; // ticks, host steps, frames, saved guest RSP
        pub(crate) const CALLER_FRAMES: u64 = 0x202; // pairs of slot VA and return RVA
        pub(crate) const PATCH_BEFORE: u64 = 0x203; // dwords before the store, U if unreadable
        pub(crate) const PATCH_AFTER: u64 = 0x204; // dwords stored
        // Root: original submission buffer base and this invocation's entry VA.
        pub(crate) const ORIGIN: u64 = 10;
        // Worker Root: source root, source buffer base, run ID, program-order part.
        pub(crate) const SHARE: u64 = 11;
        // Packet: operand index in the high 32 bits, dword in the low 32.
        pub(crate) const OPERANDS: u64 = 12;
        // Packet: private opcode as actually fetched.
        pub(crate) const PRIVATE_OP: u64 = 13;
        // Packet: selected branch, target VA, target size in dwords.
        pub(crate) const BRANCH: u64 = 14;
        // Packet: CP frame number and original error code.
        pub(crate) const FLIP_FAILURE: u64 = 15;
        // Outcome: implementation and recorded Vulkan draw or dispatch call count.
        pub(crate) const EXECUTION: u64 = 16;
        // Outcome: maximum records, byte stride, index count and indexed flag.
        pub(crate) const INDIRECT_LAYOUT: u64 = 17;
        pub(crate) const TRANSLATION_LOOKUP: u64 = 18;
        pub(crate) const TARGET_VIEW: u64 = 19;
        // Class: raw ticks, excluded ticks, recording attempt, record ordinal.
        pub(crate) const TIMING: u64 = 20;
        // Sync: the executor's existing SYNC_* access path.
        pub(crate) const SYNC_PATH: u64 = 21;
        pub(crate) const TIMING_CLOCKS: u64 = 22;
        // Length, ordered (stage, stage definition) pairs, pipeline definition.
        pub(crate) const PROGRAM: u64 = 23;
        // Stage and actual dword count, then dword pairs.
        pub(crate) const CONSTANTS: u64 = 24;
        // Before-window encoder price: component, slots, changing, iterations, ticks.
        pub(crate) const PRICE: u64 = 25;
        pub(crate) const GENERATED_STAGE: u64 = 26;
        pub(crate) const SUBMIT_SEQUENCE: u64 = 27;
    }

    pub(crate) mod signature {
        pub(crate) const PROGRAM: u64 = 1;
        pub(crate) const BOUND: u64 = 2;
        pub(crate) const GRAPHICS_PIPE: u64 = 1;
        pub(crate) const COMPUTE_PIPE: u64 = 2;
        pub(crate) const REPLACEMENT: u64 = 3;
    }

    pub(crate) mod sync {
        pub(crate) const NO_WAIT: u64 = 0x100;
        pub(crate) const SAME_QUEUE: u64 = 0x101;
        pub(crate) const LATEST_WRITER: u64 = 0x102;
        pub(crate) const SLOT: u64 = 0x103;
        pub(crate) const WRITE: u64 = 0x104;
        pub(crate) const PUBLISH: u64 = 0x105;
        pub(crate) const HOME: u64 = 0x106;
        pub(crate) const DEFERRED_CP: u64 = 0x107;
        pub(crate) const GPU_ORDER: u64 = 0x108;
        pub(crate) const OPEN_BATCH: u64 = 0x109;
        pub(crate) const COMMITTED_WRITE: u64 = 0x10a;
        pub(crate) const LABEL: u64 = 0x10b;
    }

    pub(crate) mod implementation {
        pub(crate) const REGULAR: u64 = 1;
        pub(crate) const REPEAT: u64 = 2;
        pub(crate) const RUN_OPEN: u64 = 3;
        pub(crate) const APPEND: u64 = 4;
        pub(crate) const INDIRECT: u64 = 5;
        pub(crate) const FILL: u64 = 6;
        pub(crate) const CLEAR: u64 = 7;
        pub(crate) const HELP: u64 = 8;
        pub(crate) const FALLBACK: u64 = 9;
    }

    pub(crate) mod gap {
        // Packet reached before its root was admitted.
        pub(crate) const ROOT: u64 = 1;
        pub(crate) const CLEAR_PRODUCER: u64 = 2;
    }

    pub(crate) mod disposition {
        pub(crate) const ACCEPTED: u64 = 1;
        pub(crate) const REJECTED: u64 = 2;
        pub(crate) const KEPT: u64 = 3;
        pub(crate) const DISCARDED: u64 = 4;
        pub(crate) const SUBSTITUTE: u64 = 5;
        pub(crate) const NO_OP: u64 = 6;
        pub(crate) const SKIPPED: u64 = 7;
        pub(crate) const TRUNCATED: u64 = 8;
        pub(crate) const CONDITIONAL: u64 = 9;
        pub(crate) const INVALID: u64 = 10;
        pub(crate) const UNSUPPORTED: u64 = 11;
        pub(crate) const PENDING: u64 = 12;
        pub(crate) const SUBMITTED: u64 = 13;
        pub(crate) const COMPLETE: u64 = 14;
        pub(crate) const FAILED: u64 = 15;
        pub(crate) const OBSERVED: u64 = 16;
        pub(crate) const UNPROVEN: u64 = 17;
    }

    pub(crate) mod resource {
        pub(crate) const BUFFER: u64 = 1;
        pub(crate) const IMAGE: u64 = 2;
        pub(crate) const SAMPLER: u64 = 3;
    }

    pub(crate) mod slot_access {
        pub(crate) const READ: u64 = 1;
        pub(crate) const WRITE: u64 = 2;
        pub(crate) const GPU_ADDRESS: u64 = 4;
        pub(crate) const NULL: u64 = 8;
        pub(crate) const UNBOUND: u64 = 16;
        pub(crate) const DUMMY: u64 = 32;
        pub(crate) const ATTACHMENT: u64 = 64;
        pub(crate) const GPU_RESOLVED: u64 = 128;
    }

    pub(crate) mod stage {
        pub(crate) const VERTEX: u64 = 0;
        pub(crate) const PIXEL: u64 = 1;
        pub(crate) const COMPUTE: u64 = 2;
        pub(crate) const GEOMETRY: u64 = 3;
        pub(crate) const INDEX: u64 = 0xfffc;
        pub(crate) const ARGUMENTS: u64 = 0xfffd;
        pub(crate) const ATTACHMENTS: u64 = 0xfffe;
        pub(crate) const SIDE_EFFECT: u64 = 0xffff;
    }

    pub(crate) mod upper {
        // SITE definitions by Upper RVA:
        // DRAW_WALK: draw kind, draw index, cull descriptor, view kind, view index.
        // HANDOFF: program, program kind, disposition, site RSP, missing fields.
        // COLLECTOR: collector, vector begin, vector end, site RSP, missing fields.
        // LISTED: pass kind, disposition. LOD/WHOLE/ADDED: LOD, disposition.
        // FRAME_SUBMIT: display index, caller submit object.
        pub(crate) const DRAW_WALK: u64 = 0xa1f290;
        pub(crate) const HANDOFF: u64 = 0xa21e6c;
        pub(crate) const COLLECTOR: u64 = 0xa222a8;
        pub(crate) const LISTED: u64 = 0xab4e7d;
        pub(crate) const LOD: u64 = 0xab4210;
        pub(crate) const WHOLE: u64 = 0xab4040;
        pub(crate) const ADDED: u64 = 0xabac10;
        pub(crate) const FRAME_SUBMIT: u64 = 0x911d60;

        // Gap reasons. These IDs are reserved for upper evidence.
        pub(crate) const MISSING_FIELD: u64 = 0x200;
        pub(crate) const NO_CURSOR: u64 = 0x201;
        pub(crate) const COLLECTOR_EXTENT_UNKNOWN: u64 = 0x202;
        pub(crate) const NO_FLIP_LINK: u64 = 0x203;
        pub(crate) const NO_ACTIVATION: u64 = 0x205;
        pub(crate) const COPY_ORIGIN_UNKNOWN: u64 = 0x206;
        pub(crate) const PAYLOAD_WRITE_UNPROVEN: u64 = 0x207;
    }

    pub(crate) mod buffer {
        pub(crate) const INIT: u64 = 1;
        // Span children. ALLOC carries the post-reservation cursor. POST_GROW
        // carries the allocation start if successful, otherwise the read cursor.
        // Epoch U requires independent proof that an INIT is still live.
        pub(crate) const ALLOC: u64 = 2;
        pub(crate) const POST_GROW: u64 = 3;
    }

    pub(crate) mod fiber {
        pub(crate) const INIT: u64 = 1;
        pub(crate) const FINALIZE: u64 = 2;
        pub(crate) const RESUME: u64 = 3;
        pub(crate) const SUSPEND: u64 = 4;
        pub(crate) const CONTEXT: u64 = 5;
    }

    pub(crate) mod span {
        // ARGUMENTS starts with the requested byte width, then up to 10 packet dwords.
        pub(crate) const WRITTEN: u64 = 1;
        pub(crate) const CALLER_VERIFIED: u64 = 2;
        pub(crate) const ALLOC_FAILED: u64 = 4;
    }

    pub(crate) mod patch {
        pub(crate) const PREDICATION: u64 = 1;
        pub(crate) const REG_ADDRESS: u64 = 2;
        pub(crate) const REG_COUNT: u64 = 3;
        pub(crate) const REG_ADD: u64 = 4;
    }

    pub(crate) mod copy {
        pub(crate) const TRANSLATE: u64 = 1;
    }
}

pub(crate) fn packed_slot(stage: u64, set: u64, binding: u64, array_index: u64) -> Option<u64> {
    if stage > 0xffff || set > 0xff || binding > 0xff_ffff || array_index > 0xffff {
        return None;
    }
    let slot = (stage << 48) | (set << 40) | (binding << 16) | array_index;
    (slot != U).then_some(slot)
}

#[inline]
pub(crate) fn now() -> u64 {
    let mut tick = 0i64;
    unsafe { QueryPerformanceCounter(&mut tick) };
    tick as u64
}

const WRITERS: usize = 128;
const PAGE_ROWS: usize = 1024;
pub(crate) const CAPTURE_SLICES: usize = 10;
pub(crate) const EXAMPLES_PER_SLICE: usize = 8;
pub(crate) const DETAIL_ROWS: usize = CAPTURE_SLICES * EXAMPLES_PER_SLICE * PAGE_ROWS;
pub(crate) const HISTORY_ROWS: usize = 4 * 4 * PAGE_ROWS;
const DETAIL_PAGES: usize = DETAIL_ROWS / PAGE_ROWS;
const HISTORY_PAGES: usize = HISTORY_ROWS / PAGE_ROWS;
const NO_SLOT: usize = usize::MAX;
const MAX_EPOCH: u32 = 0x7f_ffff;
const HISTORY_ID: u64 = 1 << 55;
const DETAIL: usize = 0;
const HISTORY: usize = 1;

static DETAIL_EPOCH: AtomicU32 = AtomicU32::new(0);
static DETAIL_RECORD: AtomicU32 = AtomicU32::new(0);
static HISTORY_EPOCH: AtomicU32 = AtomicU32::new(0);
static STORAGE: OnceLock<Storage> = OnceLock::new();

#[inline]
pub(crate) fn detail() -> bool {
    DETAIL_RECORD.load(Relaxed) != 0
}

pub(crate) fn history_epoch() -> u32 {
    HISTORY_EPOCH.load(Relaxed)
}

struct Page {
    committed: AtomicUsize,
    rows: Box<[UnsafeCell<MaybeUninit<Row>>]>,
}

// A page has one writer up to reset. Readers only access the immutable prefix
// published by that writer. Reset requires closed admission and quiescence.
unsafe impl Sync for Page {}

impl Page {
    fn new() -> Self {
        let mut rows = Vec::with_capacity(PAGE_ROWS);
        rows.resize_with(PAGE_ROWS, || UnsafeCell::new(MaybeUninit::<Row>::uninit()));
        let bytes = rows.as_mut_ptr().cast::<u8>();
        for offset in (0..PAGE_ROWS * ROW_BYTES).step_by(4096) {
            unsafe { bytes.add(offset).write_volatile(0) };
        }
        unsafe { bytes.add(PAGE_ROWS * ROW_BYTES - 1).write_volatile(0) };
        Self { committed: AtomicUsize::new(0), rows: rows.into_boxed_slice() }
    }

    fn push(&self, index: usize, row: Row) {
        unsafe { (*self.rows[index].get()).write(row) };
        self.committed.store(index + 1, Release);
    }

    fn prefix(&self) -> impl Iterator<Item = Row> + '_ {
        self.rows[..self.committed.load(Acquire)].iter().map(|r| unsafe { *(*r.get()).assume_init_ref() })
    }
}

#[derive(Default)]
struct Drops {
    no_writer: AtomicU64,
    no_page: AtomicU64,
    reentrant: AtomicU64,
    definition: AtomicU64,
    no_id: AtomicU64,
}

struct Bank {
    next: AtomicUsize,
    claiming: AtomicUsize,
    pages: Box<[Page]>,
    drops: Drops,
}

impl Bank {
    fn new(pages: usize) -> Self {
        Self {
            next: AtomicUsize::new(0),
            claiming: AtomicUsize::new(0),
            pages: (0..pages).map(|_| Page::new()).collect(),
            drops: Drops::default(),
        }
    }
}

struct Writer {
    live: [AtomicU32; 2],
    scope: AtomicU32,
    caller_counts: [[AtomicU64; 4]; 3],
}

impl Writer {
    const fn new() -> Self {
        Self {
            live: [const { AtomicU32::new(0) }; 2], scope: AtomicU32::new(0),
            caller_counts: [const { [const { AtomicU64::new(0) }; 4] }; 3],
        }
    }
}

const QUEUE_MARK_SLOTS: usize = 256;

struct Storage {
    queues: [AtomicPtr<super::Queue>; QUEUE_MARK_SLOTS],
    queue_overflow: AtomicBool,
    next_writer: AtomicUsize,
    writers: [Writer; WRITERS],
    banks: [Bank; 2],
}

impl Storage {
    fn new() -> Self {
        Self {
            queues: [const { AtomicPtr::new(std::ptr::null_mut()) }; QUEUE_MARK_SLOTS],
            queue_overflow: AtomicBool::new(false),
            next_writer: AtomicUsize::new(0),
            writers: [const { Writer::new() }; WRITERS],
            banks: [Bank::new(DETAIL_PAGES), Bank::new(HISTORY_PAGES)],
        }
    }
}

// The renderer already serializes queue creation and keeps each queue for the process lifetime.
pub(super) fn register_queue(index: usize, queue: &'static super::Queue) {
    let Some(storage) = STORAGE.get() else { return };
    if let Some(slot) = storage.queues.get(index) {
        slot.store(std::ptr::from_ref(queue).cast_mut(), Release);
    } else {
        storage.queue_overflow.store(true, Release);
    }
}

fn observe_queue_marks() -> Vec<(u32, u64, u64)> {
    let storage = STORAGE.get().unwrap();
    storage.queues.iter().map_while(|slot| {
        // Only register_queue publishes here. These shared references never expire.
        let q = unsafe { slot.load(Acquire).as_ref() }?;
        Some((q.id, q.submitted.load(Acquire), q.done.load(Acquire)))
    }).collect()
}

fn claim(next: &AtomicUsize, end: usize) -> Option<usize> {
    if next.load(Relaxed) >= end {
        return None;
    }
    let i = next.fetch_add(1, Relaxed);
    (i < end).then_some(i)
}

#[derive(Clone, Copy)]
struct PageCursor {
    epoch: u32,
    page: usize,
    used: usize,
}

impl PageCursor {
    const EMPTY: Self = Self { epoch: 0, page: NO_SLOT, used: 0 };
}

#[derive(Clone, Copy)]
struct Cursor {
    writer: usize,
    seq: u32,
    pages: [PageCursor; 2],
}

thread_local! {
    static CURSOR: Cell<Cursor> = const { Cell::new(Cursor { writer: NO_SLOT, seq: 0, pages: [PageCursor::EMPTY; 2] }) };
    static BUSY: Cell<bool> = const { Cell::new(false) };
    static PARENT: Cell<u64> = const { Cell::new(0) };
}

pub(crate) struct Scope {
    previous: Option<u64>,
    pin: Option<(&'static AtomicU32, u32)>,
    thread_bound: PhantomData<Rc<()>>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(previous) = self.previous {
            PARENT.with(|p| p.set(previous));
        }
        if let Some((live, previous)) = self.pin {
            live.store(previous, SeqCst);
        }
    }
}

fn id_epoch(id: u64) -> u32 {
    ((id >> 32) as u32) & MAX_EPOCH
}

/// A scope holds detail admission for synchronous children through a stop.
pub(crate) fn scope(parent: u64) -> Scope {
    if !enabled(group::LOWER) {
        return Scope { previous: None, pin: None, thread_bound: PhantomData };
    }
    let mut scope = (parent != 0 && parent & HISTORY_ID == 0).then(|| pin_detail(id_epoch(parent))).flatten()
        .unwrap_or(Scope { previous: None, pin: None, thread_bound: PhantomData });
    scope.previous = Some(PARENT.with(|p| p.replace(parent)));
    scope
}

pub(crate) struct CallerProbe {
    counts: &'static [[AtomicU64; 4]; 3],
    _pin: Scope,
}

impl CallerProbe {
    pub(crate) fn begin(collect: bool) -> Option<Self> {
        if !collect {
            return None;
        }
        let pin = pin_detail(DETAIL_RECORD.load(Relaxed))?;
        let writer = CURSOR.with(Cell::get).writer;
        Some(Self { counts: &STORAGE.get()?.writers[writer].caller_counts, _pin: pin })
    }

    pub(crate) fn finish(self, kind: u64, [ticks, steps, resolved]: [u64; 3]) {
        let bucket = match kind {
            code::kind::DRAW => 0,
            code::kind::DISPATCH => 1,
            _ => 2,
        };
        for (counter, value) in self.counts[bucket].iter().zip([1, ticks, steps, resolved]) {
            counter.fetch_add(value, Relaxed);
        }
    }
}

fn pin_detail(epoch: u32) -> Option<Scope> {
    if epoch == 0 { return None; }
    let storage = STORAGE.get()?;
    let mut cursor = CURSOR.with(Cell::get);
    if cursor.writer == NO_SLOT {
        cursor.writer = writer_for(storage, DETAIL, epoch, false)?;
        CURSOR.with(|c| c.set(cursor));
    }
    let live = &storage.writers[cursor.writer].scope;
    let old = live.load(Relaxed);
    let pin = if old == epoch {
        None
    } else {
        if old != 0 { return None; }
        live.store(epoch, SeqCst);
        if DETAIL_EPOCH.load(SeqCst) != epoch {
            live.store(old, SeqCst);
            return None;
        }
        Some((live, old))
    };
    Some(Scope { previous: None, pin, thread_bound: PhantomData })
}

// Capture the queue insertion time under its existing lock. The pin lets
// this writer encode its bounded row list after releasing that lock.
pub(in crate::gpu) struct SubmitStamp {
    epoch: u32,
    tick: u64,
    graphics_sequence: u64,
    _pin: Scope,
}

impl SubmitStamp {
    pub(in crate::gpu) fn capture(graphics_sequence: u64) -> Option<Self> {
        if !enabled(group::LOWER) {
            return None;
        }
        let epoch = DETAIL_RECORD.load(Relaxed);
        let pin = pin_detail(epoch)?;
        Some(Self { epoch, tick: now(), graphics_sequence, _pin: pin })
    }

    pub(in crate::gpu) fn row(&self, words: [u64; 8]) -> u64 {
        let stamp = Some((self.epoch, self.tick));
        let id = emit_inner(Tag::Submit, 0, words, false, stamp);
        if id != 0 && words[7] == code::disposition::ACCEPTED {
            emit_inner(Tag::Words, id, [code::words::SUBMIT_SEQUENCE, 0, 1, self.graphics_sequence, U, U, U, U], false, stamp);
        }
        id
    }
}

pub(crate) fn current() -> u64 {
    if !enabled(group::LOWER) { 0 } else { PARENT.with(Cell::get) }
}

fn writer_for(storage: &Storage, bank_id: usize, epoch: u32, flip_admitted: bool) -> Option<usize> {
    struct Claiming<'a>(&'a AtomicUsize);
    impl Drop for Claiming<'_> {
        fn drop(&mut self) { self.0.fetch_sub(1, Release); }
    }
    let bank = &storage.banks[bank_id];
    bank.claiming.fetch_add(1, SeqCst);
    let _claiming = Claiming(&bank.claiming);
    let active = if bank_id == DETAIL { &DETAIL_EPOCH } else { &HISTORY_EPOCH };
    if !flip_admitted && active.load(SeqCst) != epoch {
        return None;
    }
    let claimed = claim(&storage.next_writer, WRITERS);
    if claimed.is_none() {
        bank.drops.no_writer.fetch_add(1, Relaxed);
    }
    claimed
}

struct Emission<'a> {
    live: Option<&'a AtomicU32>,
    busy: &'a Cell<bool>,
}

impl Drop for Emission<'_> {
    fn drop(&mut self) {
        if let Some(live) = self.live {
            live.store(0, Release);
        }
        self.busy.set(false);
    }
}

fn history_tag(tag: Tag, w: &[u64; 8]) -> bool {
    matches!(tag, Tag::Publish | Tag::Lifetime) || (tag == Tag::Buffer && w[5] == code::buffer::INIT)
}

fn history_context(tag: Tag) -> bool {
    matches!(tag, Tag::Upper | Tag::Identity | Tag::Words | Tag::Gap)
}

pub(crate) fn emit(tag: Tag, parent: u64, w: [u64; 8]) -> u64 {
    emit_inner(tag, parent, w, false, None)
}

/// Use for boot-lifetime roots whose history must continue inside a window.
/// Children of a history ID automatically use the history bank.
pub(crate) fn emit_history(tag: Tag, parent: u64, w: [u64; 8]) -> u64 {
    emit_inner(tag, parent, w, true, None)
}

fn emit_inner(tag: Tag, parent: u64, w: [u64; 8], history: bool, admitted_stamp: Option<(u32, u64)>) -> u64 {
    if admitted_stamp.is_none() && level() == 0 {
        return 0;
    }
    // A root needs a generation-qualified watch key. The existing upper
    // and lower sites still lack a proven connection to these watch keys.
    if parent == 0 {
        return 0;
    }
    let Some(storage) = STORAGE.get() else { return 0 };
    let detail_epoch = DETAIL_EPOCH.load(SeqCst);
    let parent_epoch = id_epoch(parent);
    let parent_history = parent & HISTORY_ID != 0;
    let recording = DETAIL_RECORD.load(Relaxed);
    let bank_id = if history || history_tag(tag, &w) || parent_history || (parent == 0 && recording == 0 && history_context(tag)) {
        HISTORY
    } else {
        DETAIL
    };
    let epoch = if let Some((epoch, _)) = admitted_stamp {
        epoch
    } else if bank_id == DETAIL {
        if parent != 0 { parent_epoch } else { recording }
    } else {
        HISTORY_EPOCH.load(SeqCst)
    };
    if epoch == 0 {
        return 0;
    }
    let bank = &storage.banks[bank_id];
    BUSY.with(|busy| {
        if busy.replace(true) {
            bank.drops.reentrant.fetch_add(1, Relaxed);
            return 0;
        }
        let mut cursor = CURSOR.with(Cell::get);
        if cursor.writer == NO_SLOT {
            let Some(writer) = writer_for(storage, bank_id, epoch, admitted_stamp.is_some()) else {
                busy.set(false);
                return 0;
            };
            cursor.writer = writer;
            CURSOR.with(|c| c.set(cursor));
        }
        let writer = &storage.writers[cursor.writer];
        let pinned = bank_id == DETAIL && (admitted_stamp.is_some() || writer.scope.load(Relaxed) == epoch);
        let live = (!pinned).then(|| {
            let live = &writer.live[bank_id];
            live.store(epoch, SeqCst);
            live
        });
        let _emission = Emission { live, busy };
        let admitted = if pinned {
            true
        } else if bank_id == HISTORY {
            HISTORY_EPOCH.load(SeqCst) == epoch
        } else {
            let late = parent != 0 && (matches!(tag, Tag::Outcome | Tag::Batch | Tag::Gap | Tag::Words)
                || (tag == Tag::Sync && matches!(w[7], code::sync::PUBLISH | code::sync::COMMITTED_WRITE)));
            detail_epoch == epoch && DETAIL_EPOCH.load(SeqCst) == epoch && (recording == epoch || late)
        };
        if !admitted {
            return 0;
        }
        if tag == Tag::Words && (w[2] > 5 || w[1].checked_add(w[2]).is_none()) {
            bank.drops.definition.fetch_add(1, Relaxed);
            return 0;
        }
        let Some(seq) = cursor.seq.checked_add(1) else {
            bank.drops.no_id.fetch_add(1, Relaxed);
            return 0;
        };
        let page = &mut cursor.pages[bank_id];
        if bank_id == DETAIL && page.epoch != epoch {
            *page = PageCursor::EMPTY;
            page.epoch = epoch;
        }
        if page.page == NO_SLOT || page.used == PAGE_ROWS {
            let Some(index) = claim(&bank.next, bank.pages.len()) else {
                bank.drops.no_page.fetch_add(1, Relaxed);
                if tag == Tag::Words {
                    bank.drops.definition.fetch_add(1, Relaxed);
                }
                return 0;
            };
            page.page = index;
            page.used = 0;
        }
        // ID bits: writer plus one [63:56], history [55], epoch [54:32],
        // writer-local sequence [31:0]. A writer's sequence spans both banks.
        let id = ((cursor.writer as u64 + 1) << 56) | ((bank_id as u64) << 55) | ((epoch as u64) << 32) | u64::from(seq);
        let tick = admitted_stamp.map_or_else(now, |(_, tick)| tick);
        let row = Row { tick, id, parent, w, epoch, tag: tag as u16, writer: cursor.writer as u16 };
        bank.pages[page.page].push(page.used, row);
        page.used += 1;
        cursor.seq = seq;
        CURSOR.with(|c| c.set(cursor));
        id
    })
}

fn definition_overflow() {
    if let Some(storage) = STORAGE.get() {
        storage.banks[DETAIL].drops.definition.fetch_add(1, Relaxed);
    }
}

/// Emit a full definition without heap storage. The first row belongs to
/// parent. Every continuation names the first row instead.
pub(crate) fn words(parent: u64, kind: u64, words: &[u64]) -> u64 {
    if parent == 0 {
        return 0;
    }
    let mut first = 0;
    for (i, chunk) in words.chunks(5).enumerate() {
        let mut w = [U; 8];
        w[..3].copy_from_slice(&[kind, (i * 5) as u64, chunk.len() as u64]);
        w[3..3 + chunk.len()].copy_from_slice(chunk);
        let id = emit(Tag::Words, if first == 0 { parent } else { first }, w);
        if id == 0 {
            return 0;
        }
        if first == 0 {
            first = id;
        }
    }
    first
}

const REF_US: u64 = 500;
const REF_GAP_US: u64 = 4 * REF_US;
const REF_CAPACITY: usize = 65_536;
const BOUNDARY_COUNT: usize = 10;
const SCRATCH: usize = 256;
// The reference bank pays for both scratch rings and receipt records.
const REF_AUX_BYTES: usize = super::flightrec::MEASUREMENT_BYTES
    + std::mem::size_of::<Mutex<Reference>>() + std::mem::size_of::<Reference>()
    + 2 * std::mem::size_of::<EdgeSamples>() + std::mem::size_of::<[EdgePair; BOUNDARY_COUNT]>();
const REF_SAMPLES: usize = REF_CAPACITY - REF_AUX_BYTES.div_ceil(std::mem::size_of::<Sample>());
static REFERENCE_BURST: AtomicU32 = AtomicU32::new(0);
const LEVEL_CHANGES: usize = 1_024;

static FLIP_ACTIVE: AtomicU32 = AtomicU32::new(0);
static FLIP_COUNT: AtomicU32 = AtomicU32::new(0);
static REQUESTED: AtomicU32 = AtomicU32::new(0);
static DETAIL_FROM: AtomicU64 = AtomicU64::new(U);
static SAMPLING: AtomicBool = AtomicBool::new(false);
static FIRST_FLIP: AtomicU64 = AtomicU64::new(U);
static LAST_FLIP: AtomicU64 = AtomicU64::new(U);
static TRAIL_FLIP: AtomicU64 = AtomicU64::new(U);
static FIRST_TICK: AtomicU64 = AtomicU64::new(0);
static LAST_TICK: AtomicU64 = AtomicU64::new(0);
static TRAIL_TICK: AtomicU64 = AtomicU64::new(0);
static CONTROL: OnceLock<Mutex<Control>> = OnceLock::new();
static REFERENCE: OnceLock<Mutex<Reference>> = OnceLock::new();

#[derive(Clone, Copy, Default)]
struct Sample {
    tick_before: u64,
    clock_before: u64,
    counts: [u64; 4],
    clock_after: u64,
    tick_after: u64,
}

impl Sample {
    fn read() -> Self {
        let tick_before = now();
        let clock_before = super::flightrec::accepted_clock();
        let counts = [
            super::cp::DRAWS.load(Relaxed),
            super::cp::DISPATCHES.load(Relaxed),
            super::exec::draw::DRAWN.load(Relaxed),
            super::exec::EXECUTED.load(Relaxed),
        ];
        std::sync::atomic::fence(Acquire);
        let clock_after = super::flightrec::accepted_clock();
        Self { tick_before, clock_before, counts, clock_after, tick_after: now() }
    }

    fn fields(self) -> [u64; 8] {
        let [draw, dispatch, executed_draw, executed_dispatch] = self.counts;
        [self.tick_before, self.clock_before / 2, draw, dispatch, executed_draw, executed_dispatch, self.clock_after / 2, self.tick_after]
    }

    fn stable(self) -> bool {
        self.clock_before & 1 == 0 && self.clock_before == self.clock_after
    }

    fn sequence(self) -> Option<u64> {
        self.stable().then_some(self.clock_before / 2)
    }
}

struct StatusSample {
    audit: Option<Box<execution::StatusCut>>,
    before: Sample,
    after: Sample,
    draw: u64,
    dispatch: u64,
}

#[derive(Clone, Copy)]
struct Burst {
    epoch: u32,
    reset_sequence: u64,
    frequency: u64,
}

#[derive(Clone, Copy)]
struct Bracket {
    accepted: Option<super::flightrec::AcceptedFlip>,
    sample_indices: [u64; 2],
    width: u64,
    reason: u64,
}

impl Bracket {
    const UNSEEN: Self = Self { accepted: None, sample_indices: [U; 2], width: U, reason: 1 };
}

struct Reference {
    samples: Vec<Sample>,
    previous: Option<Sample>,
    burst: Option<Burst>,
    brackets: [Bracket; BOUNDARY_COUNT],
    burst_cycles: u64,
    stop_tick: u64,
    capturing: bool,
    end_sequence: Option<u64>,
    ended: bool,
    dropped: u64,
}

impl Reference {
    fn new() -> Self {
        let mut samples = vec![Sample::default(); REF_SAMPLES];
        // Reserve the same resident buffer for every condition.
        for sample in samples.iter_mut().step_by(64) {
            unsafe { std::ptr::addr_of_mut!(sample.tick_before).write_volatile(0) };
        }
        if let Some(last) = samples.last_mut() {
            unsafe { std::ptr::addr_of_mut!(last.tick_after).write_volatile(0) };
        }
        samples.clear();
        Self {
            samples, previous: None, burst: None, brackets: [Bracket::UNSEEN; BOUNDARY_COUNT],
            burst_cycles: 0, stop_tick: 0, capturing: false, end_sequence: None, ended: false, dropped: 0,
        }
    }

    fn push(&mut self, sample: Sample) -> u64 {
        if self.samples.last().is_some_and(|last| last.fields() == sample.fields()) {
            return (self.samples.len() - 1) as u64;
        }
        if self.samples.len() < REF_SAMPLES {
            let index = self.samples.len() as u64;
            self.samples.push(sample);
            index
        } else {
            self.dropped += 1;
            U
        }
    }

    fn bracket(&mut self, role: usize, accepted: Option<super::flightrec::AcceptedFlip>, before: Option<Sample>, after: Option<Sample>, frequency: u64) {
        let mut bracket = Bracket { accepted, ..Bracket::UNSEEN };
        bracket.sample_indices = [before.map_or(U, |s| self.push(s)), after.map_or(U, |s| self.push(s))];
        if let (Some(a), Some(b)) = (before, after) {
            bracket.width = b.tick_after.saturating_sub(a.tick_before);
            if let Some(flip) = accepted {
                bracket.reason = if bracket.sample_indices.contains(&U) {
                    5 // reference bank full
                } else {
                    bracket_miss(a, b, flip, frequency)
                };
            }
        } else {
            bracket.reason = if accepted.is_some() { 2 } else { 3 }; // scratch miss / record miss
        }
        self.brackets[role] = bracket;
    }
}

const SIDE_SAMPLES: usize = SCRATCH / 2;
type EdgePair = (Option<super::flightrec::AcceptedFlip>, Option<Sample>, Option<Sample>);

struct EdgeSamples {
    ring: [Sample; SIDE_SAMPLES],
    written: usize,
}

impl EdgeSamples {
    const EMPTY: Self = Self { ring: [Sample { tick_before: 0, clock_before: 0,
        counts: [0; 4], clock_after: 0, tick_after: 0 }; SIDE_SAMPLES], written: 0 };

    fn push(&mut self, sample: Sample) {
        self.ring[self.written % SIDE_SAMPLES] = sample;
        self.written += 1;
    }

    fn iter(&self) -> impl DoubleEndedIterator<Item = Sample> + '_ {
        (self.written.saturating_sub(SIDE_SAMPLES)..self.written).map(|i| self.ring[i % SIDE_SAMPLES])
    }
}

fn enclosing_samples(
    prior: &EdgeSamples, current: &EdgeSamples, receipt: super::flightrec::AcceptedFlip,
) -> (Option<Sample>, Option<Sample>) {
    let mut left = prior.iter().rev().filter(|s| {
        s.sequence().and_then(|n| n.checked_add(1)) == Some(receipt.sequence) && s.tick_after <= receipt.tick
    });
    let mut right = current.iter().filter(|s| {
        s.sequence() == Some(receipt.sequence) && s.tick_before >= receipt.tick
    });
    let (before, after) = (left.next(), right.next());
    let (Some(before), Some(after)) = (before, after) else { return (before, after) };
    if before.tick_after < after.tick_before {
        return (Some(before), Some(after));
    }
    let earlier = left.find(|s| s.tick_after < receipt.tick).map(|s| (s, after));
    let later = right.find(|s| s.tick_before > receipt.tick).map(|s| (before, s));
    [later, earlier].into_iter().flatten()
        .min_by_key(|(a, b)| b.tick_after.saturating_sub(a.tick_before))
        .map_or((Some(before), None), |(a, b)| (Some(a), Some(b)))
}

fn sample_boundaries(reference: &Mutex<Reference>, burst: Burst, previous: Option<Sample>, first: Sample) {
    let start_cycles = super::threadcpu::own_cycles();
    let mut prior = EdgeSamples::EMPTY;
    let mut current = EdgeSamples::EMPTY;
    let mut sequence = None;
    if let Some(s) = previous.filter(|s| s.stable()) {
        sequence = s.sequence();
        current.push(s);
    }
    let mut local: [EdgePair; BOUNDARY_COUNT] = [(None, None, None); BOUNDARY_COUNT];
    let mut role = 0;
    let mut last = previous;
    let mut first = Some(first);
    while role < BOUNDARY_COUNT && REFERENCE_BURST.load(Acquire) == burst.epoch {
        let sample = first.take().unwrap_or_else(Sample::read);
        let Some(n) = sample.sequence() else { continue };
        last = Some(sample);
        if sequence != Some(n) {
            std::mem::swap(&mut prior, &mut current);
            current.written = 0;
            sequence = Some(n);
        }
        current.push(sample);

        while role < BOUNDARY_COUNT {
            let expected = burst.reset_sequence + 1 + role as u64;
            if n < expected {
                break;
            }
            let accepted = super::flightrec::accepted(expected);
            if n == expected {
                // Keep equal-QPC samples. Confirm this sequence also has a
                // sample strictly after the receipt before finalizing the pair.
                let Some(receipt) = accepted.filter(|f| sample.tick_before > f.tick) else { break };
                let (before, mut after) = enclosing_samples(&prior, &current, receipt);
                if current.written > SIDE_SAMPLES {
                    // A tie may have overwritten a closer eligible sample.
                    after = None;
                }
                local[role] = (accepted, before, after);
            } else {
                local[role] = (accepted, None, None);
            }
            role += 1;
        }
    }
    let mut r = reference.lock().unwrap();
    if r.burst.is_some_and(|b| b.epoch == burst.epoch) {
        for (role, (receipt, before, after)) in local.into_iter().take(role).enumerate() {
            r.bracket(role, receipt, before, after, burst.frequency);
        }
        r.burst_cycles = super::threadcpu::own_cycles().saturating_sub(start_cycles);
        r.previous = last;
        r.burst = None;
        REFERENCE_BURST.store(0, Release);
    }
}

fn sampler() {
    let reference = REFERENCE.get().unwrap();
    while SAMPLING.load(Acquire) {
        let sample = Sample::read();
        {
            let mut r = reference.lock().unwrap();
            if let Some(burst) = r.burst.filter(|b| REFERENCE_BURST.load(Acquire) == b.epoch) {
                let previous = r.previous;
                drop(r);
                sample_boundaries(reference, burst, previous, sample);
                continue;
            }
            if r.capturing {
                if sample.stable() {
                    r.push(sample);
                }
                let guard = r.end_sequence.zip(sample.sequence()).is_some_and(|(end, n)| n >= end);
                if guard || (r.stop_tick != 0 && sample.tick_before >= r.stop_tick) {
                    r.capturing = false;
                    r.ended = true;
                }
            }
            if sample.stable() {
                r.previous = Some(sample);
            }
        }
        thread::park_timeout(Duration::from_micros(REF_US));
    }
}

pub(crate) fn reference(on: bool) -> Result<(), String> {
    let mut control = test_boot()?;
    if on && control.sampler.is_none() {
        if !super::flightrec::on() {
            return Err("native reference requires DS_FLIGHTREC=1".into());
        }
        super::flightrec::measurement_enable(true);
        SAMPLING.store(true, Release);
        match thread::Builder::new().name("native-reference".into()).spawn(sampler) {
            Ok(handle) => control.sampler = Some(handle),
            Err(e) => {
                SAMPLING.store(false, Release);
                super::flightrec::measurement_enable(false);
                return Err(e.to_string());
            }
        }
    } else if !on {
        if let Some(handle) = control.sampler.take() {
            SAMPLING.store(false, Release);
            super::flightrec::measurement_enable(false);
            REFERENCE_BURST.store(0, Release);
            handle.thread().unpark();
            handle.join().map_err(|_| "native reference sampler failed".to_owned())?;
            let mut r = REFERENCE.get().unwrap().lock().unwrap();
            r.previous = None;
            r.capturing = false;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct LevelChange {
    before: u64,
    after: u64,
    level: u64,
    history_epoch: u32,
}

struct Window {
    label: &'static str,
    epoch: u32,
    level: u64,
    mask: u64,
    effective: u32,
    quiet: bool,
    flips: u32,
    reset_tick: u64,
    reset_sequence: Option<u64>,
    report_tick: u64,
    stop_tick: u64,
    queues_at_reset: Vec<(u32, u64, u64)>,
    queues_at_stop: Vec<(u32, u64, u64)>,
    submission_drops_at_reset: u64,
    submission_drops: u64,
    span_loss_at_reset: u64,
    queue_marks_full: bool,
    pre_status: Option<StatusSample>,
    post_status: Option<StatusSample>,
    invalid_level: bool,
    preflight: Option<probe::Kind>,
}

impl Window {
    fn invalidate_selection(&mut self) {
        if self.stop_tick == 0 {
            self.invalid_level = true;
            self.stop_probes();
        }
    }

    fn stop_probes(&self) {
        cancel_preflight(self);
        if let Some(kind) = self.window_probe() {
            probe::stop(kind);
        }
    }

    fn window_probe(&self) -> Option<probe::Kind> {
        match (self.label, self.effective) {
            ("E", group::ENTRY_PROBE) => Some(probe::Kind::Entry),
            ("K", group::PACKET_PROBE) => Some(probe::Kind::Packets),
            _ => None,
        }
    }
}

struct Control {
    series: Series,
    epoch: u32,
    history_epoch: u32,
    frequency: u64,
    boot_tick: u64,
    pid: u32,
    build: String,
    revision: String,
    revision_kind: u64,
    changes: Vec<LevelChange>,
    dropped_changes: u64,
    sampler: Option<JoinHandle<()>>,
    window: Option<Window>,
    published_epoch: Option<u32>,
}

pub(super) fn full_revision(s: &str) -> bool {
    matches!(s.len(), 40 | 64) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn build_revision() -> (String, u64) {
    if let Some(revision) = option_env!("DS_NATIVE_OBSERVE_REVISION").filter(|s| full_revision(s)) {
        return (revision.to_owned(), 1);
    }
    // Older files can still carry a diagnostic executable-name hint.
    let is_revision = |s: &str| (7..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit());
    if let Ok(exe) = std::env::current_exe() {
        if let Some(revision) = exe.file_stem().and_then(|s| s.to_str()).and_then(|s| s.strip_prefix("dsport-")).filter(|s| is_revision(s)) {
            return (revision.to_owned(), 2);
        }
    }
    (String::new(), 0)
}

fn start_boot(boot_level: u64) {
    let boot_tick = now();
    let mut frequency = 0;
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency) };
    let _ = STORAGE.set(Storage::new());
    watch::start(boot_tick);
    span::initialize();
    let _ = REFERENCE.set(Mutex::new(Reference::new()));
    execution::init_accounts();
    population::init();
    lower::init_submissions();
    let (revision, revision_kind) = build_revision();
    let mut changes = Vec::with_capacity(LEVEL_CHANGES);
    HISTORY_EPOCH.store(1, SeqCst);
    changes.push(LevelChange { before: boot_tick, after: now(), level: boot_level, history_epoch: 1 });
    let _ = CONTROL.set(Mutex::new(Control {
        series: Series::Undecided,
        epoch: 0,
        history_epoch: 1,
        frequency: frequency as u64,
        boot_tick,
        pid: std::process::id(),
        build: crate::build_id(),
        revision,
        revision_kind,
        changes,
        dropped_changes: 0,
        sampler: None,
        window: None,
        published_epoch: None,
    }));
    signature::price();
}

fn test_boot() -> Result<std::sync::MutexGuard<'static, Control>, String> {
    CONTROL.get().map(|control| control.lock().unwrap()).ok_or_else(|| {
        "native observe was off at load; observation sites and publication history require DS_NATIVE_OBSERVE at boot".into()
    })
}

fn record_level(value: u64) -> bool {
    let Some(control) = CONTROL.get() else {
        unsafe { (*super::tune::native_observe_word()).store(value, Relaxed) };
        return true;
    };
    let mut c = control.lock().unwrap();
    let old = level();
    if old == value {
        return true;
    }
    let epoch = if old == 0 && value != 0 {
        if c.history_epoch == MAX_EPOCH {
            return false;
        }
        c.history_epoch += 1;
        c.history_epoch
    } else if value == 0 {
        0
    } else {
        c.history_epoch
    };
    if let Some(win) = c.window.as_mut() {
        win.invalidate_selection();
    }
    let before = now();
    HISTORY_EPOCH.store(epoch, SeqCst);
    // Keep the gate and bounds ordered against other control writes.
    unsafe { (*super::tune::native_observe_word()).store(value, Relaxed) };
    update_groups(value, super::tune::native_observe_mask());
    let change = LevelChange { before, after: now(), level: value, history_epoch: epoch };
    if c.changes.len() < LEVEL_CHANGES {
        c.changes.push(change);
    } else {
        c.dropped_changes += 1;
    }
    true
}

pub(crate) fn arm(label: &str, flips: u32) -> Result<(), String> {
    let mut c = test_boot()?;
    let series = match (c.series, c.epoch, label) {
        (Series::Undecided, 0, "X") if entry_boot() => Series::EntryCoverage,
        (Series::Undecided, 1, "O") => Series::Normal,
        (Series::Undecided, 1, "C") => Series::Diagnostic,
        (Series::Undecided, 1, "K") => Series::PacketDiagnostic,
        (series, _, _) => series,
    };
    let Some(condition) = series.entries().get(c.epoch as usize).filter(|c| c.label == label) else {
        return Err("native arm label is out of sequence".into());
    };
    if flips != 8 {
        return Err("native arm requires exactly eight measured flips".into());
    }
    if level() != condition.level || super::tune::native_observe_mask() != condition.mask {
        return Err(format!("native arm {label} requires native_observe {} and native_observe_mask {}", condition.level, condition.mask));
    }
    if c.window.is_some() {
        return Err("native arm requires the previous window to be dumped".into());
    }
    if c.epoch == MAX_EPOCH {
        return Err("native window IDs exhausted".into());
    }
    if condition.mask == u64::from(group::PACKET_PROBE) {
        probe::init_packets();
    }
    c.series = series;
    c.epoch += 1;
    c.window = Some(Window {
        label: condition.label, level: condition.level, mask: condition.mask,
        effective: EFFECTIVE.load(Relaxed) & group::ALL,
        quiet: condition.quiet, epoch: c.epoch, flips,
        reset_tick: 0, reset_sequence: None, report_tick: 0, stop_tick: 0,
        queues_at_reset: Vec::new(), queues_at_stop: Vec::new(),
        submission_drops_at_reset: 0, submission_drops: 0, span_loss_at_reset: 0, queue_marks_full: false,
        pre_status: None, post_status: None,
        invalid_level: false, preflight: None,
    });
    Ok(())
}

fn scheduled_preflight(series: Series, label: &str) -> Option<probe::Kind> {
    match (series, label) {
        (Series::Normal, "O") => Some(probe::Kind::Hits),
        (Series::Normal | Series::EntryCoverage, "S") => Some(probe::Kind::Packets),
        _ => None,
    }
}

pub(crate) fn preflight(kind: &str) -> Result<(), String> {
    let mut c = test_boot()?;
    let series = c.series;
    let Some(expected) = c.window.as_ref().and_then(|w| scheduled_preflight(series, w.label)) else {
        return Err("native preflight is unexpected for this window".into());
    };
    let win = c.window.as_mut().unwrap();
    if win.invalid_level || probe::Kind::parse(kind) != Some(expected) || win.preflight.is_some()
        || win.reset_tick != 0 || win.stop_tick != 0 || win.pre_status.is_some()
        || win.level != level() || win.mask != super::tune::native_observe_mask()
        || !entry_boot() || !super::flightrec::measurement_on()
    {
        return Err("native preflight does not match the armed settle".into());
    }
    if expected == probe::Kind::Packets {
        probe::init_packets();
    }
    win.preflight = Some(expected);
    let raw = super::flightrec::accepted_clock();
    if raw & 1 != 0 || !probe::start(expected, raw / 2) {
        return Err("native preflight could not establish a stable origin".into());
    }
    Ok(())
}

fn cancel_preflight(win: &Window) {
    if let Some(kind) = win.preflight {
        probe::stop(kind);
    }
}

pub(crate) fn profile_reset() -> bool {
    let Ok(mut c) = test_boot() else { return false };
    let frequency = c.frequency;
    let sampler = c.sampler.as_ref().map(|h| h.thread().clone());
    let Some(win) = c.window.as_mut().filter(|w| w.reset_tick == 0 && w.stop_tick == 0) else { return false };
    cancel_preflight(win);
    if enabled(group::LOWER) {
        win.queues_at_reset = observe_queue_marks();
        win.submission_drops_at_reset = lower::submission_footprint()[2];
    }
    win.invalid_level |= win.level != level() || win.mask != super::tune::native_observe_mask();
    let origin = super::flightrec::measurement_origin();
    win.reset_tick = origin.map_or_else(now, |(_, tick)| tick);
    win.reset_sequence = origin.map(|(sequence, _)| sequence);

    let mut reference = REFERENCE.get().unwrap().lock().unwrap();
    reference.samples.clear();
    reference.brackets = [Bracket::UNSEEN; BOUNDARY_COUNT];
    reference.burst_cycles = 0;
    reference.stop_tick = 0;
    reference.ended = false;
    reference.dropped = 0;
    reference.capturing = SAMPLING.load(Acquire);
    reference.end_sequence = win.reset_sequence.and_then(|base| base.checked_add(BOUNDARY_COUNT as u64));
    reference.burst = win.reset_sequence.filter(|_| !win.quiet)
        .map(|reset_sequence| Burst { epoch: win.epoch, reset_sequence, frequency });
    if reference.burst.is_some() && reference.capturing {
        REFERENCE_BURST.store(win.epoch, Release);
    }
    drop(reference);
    if let Some(sampler) = sampler {
        sampler.unpark();
    }

    if let Some(kind) = win.window_probe().filter(|_| !win.invalid_level) {
        win.invalid_level = !win.reset_sequence.is_some_and(|seq| probe::start(kind, seq));
    }
    if win.effective & group::LOWER != 0 && !win.invalid_level {
        win.invalid_level = !lower::provision(win.epoch, win.reset_sequence);
    }
    if group::effective(win.level, win.mask) & group::PRODUCERS != 0 && !win.invalid_level {
        population::reset();
        win.span_loss_at_reset = span::losses();
        FLIP_COUNT.store(0, Relaxed);
        REQUESTED.store(win.flips, Relaxed);
        DETAIL_FROM.store(win.reset_sequence.unwrap_or(U), Relaxed);
        for flip in [&FIRST_FLIP, &LAST_FLIP, &TRAIL_FLIP] {
            flip.store(U, Relaxed);
        }
        for tick in [&FIRST_TICK, &LAST_TICK, &TRAIL_TICK] {
            tick.store(0, Relaxed);
        }
        DETAIL_RECORD.store(win.epoch, Relaxed);
        DETAIL_EPOCH.store(win.epoch, SeqCst);
    }
    // A contended measurement reset still consumes the paired recorder reset.
    super::flightrec::measurement_on()
}

pub(crate) fn profile_report() {
    if let Ok(mut c) = test_boot() {
        if let Some(win) = c.window.as_mut().filter(|w| w.reset_tick != 0 && w.stop_tick == 0) {
            win.report_tick = now();
        }
    }
}

pub(crate) fn status_before() -> Option<impl FnOnce(&str)> {
    let control = CONTROL.get()?;
    let c = control.lock().unwrap();
    let win = c.window.as_ref()?;
    let epoch = win.epoch;
    if win.reset_tick == 0 {
        cancel_preflight(win);
    }
    let before = Sample::read();
    if enabled(group::LOWER) && win.stop_tick == 0 {
        execution::prepare_status();
    }
    drop(c);
    Some(move |status: &str| {
        let audit = execution::take_status();
        let after = Sample::read();
        let parse = |s: &str| s.split_whitespace().next_back()?.parse().ok();
        let Some(line) = status.lines().find_map(|line| line.trim().strip_prefix("gpu exec: ")) else { return };
        let Some(dispatch) = line.split_once(" dispatches executed").and_then(|(s, _)| parse(s)) else { return };
        let Some(draw) = line.split_once(" draws executed").and_then(|(s, _)| parse(s)) else { return };
        let mut c = control.lock().unwrap();
        let Some(win) = c.window.as_mut().filter(|w| w.epoch == epoch && w.stop_tick == 0) else { return };
        let sample = StatusSample { audit, before, after, draw, dispatch };
        if win.reset_tick == 0 {
            win.pre_status = Some(sample);
        } else if win.report_tick != 0 {
            win.post_status = Some(sample);
        }
    })
}

/// L1 calls this once on the graphics CP for each successfully accepted flip.
pub(crate) fn flip(n: u64, submit: u64) {
    flip_with_ticket(n, submit, U);
}

/// Use when the existing flip path supplies a proven ticket for this packet.
pub(crate) fn flip_with_ticket(n: u64, submit: u64, ticket: u64) {
    record_flip(n, submit, ticket, U, U, None);
}

pub(crate) fn accepted_flip(accepted: super::flightrec::AcceptedFlip) {
    let receipt = accepted.receipt;
    record_flip(
        accepted.sequence, accepted.submission, receipt.ticket.unwrap_or(U),
        receipt.display_ordinal, receipt.generation, Some(accepted.tick),
    );
}

fn record_flip(n: u64, _submit: u64, _ticket: u64, _display: u64, _generation: u64, boundary_tick: Option<u64>) {
    if !capture(group::PRODUCERS) {
        return;
    }
    let epoch = DETAIL_EPOCH.load(SeqCst);
    if epoch == 0 || DETAIL_RECORD.load(Relaxed) != epoch {
        return;
    }
    struct FlipAdmission;
    impl Drop for FlipAdmission {
        fn drop(&mut self) { FLIP_ACTIVE.store(0, SeqCst); }
    }
    FLIP_ACTIVE.store(epoch, SeqCst);
    let _admitted = FlipAdmission;
    if DETAIL_EPOCH.load(SeqCst) != epoch {
        return;
    }

    let requested = REQUESTED.load(Relaxed);
    let seen = if boundary_tick.is_some() {
        let Some(index) = n.checked_sub(DETAIL_FROM.load(Relaxed)).and_then(|d| d.checked_sub(1)) else { return };
        if index > u64::from(requested) + 1 {
            DETAIL_RECORD.store(0, Relaxed);
            return;
        }
        index as u32
    } else {
        if DETAIL_FROM.load(Relaxed) != U {
            return;
        }
        FLIP_COUNT.load(Relaxed)
    };
    let tick = boundary_tick.unwrap_or_else(now);
    FLIP_COUNT.store(seen + 1, Relaxed);
    if seen == 0 {
        FIRST_FLIP.store(n, Relaxed);
        FIRST_TICK.store(tick, Relaxed);
    } else if seen == requested {
        LAST_FLIP.store(n, Relaxed);
        LAST_TICK.store(tick, Relaxed);
    } else if seen == requested + 1 {
        TRAIL_FLIP.store(n, Relaxed);
        TRAIL_TICK.store(tick, Relaxed);
        DETAIL_RECORD.store(0, Relaxed);
    }
}

pub(crate) fn stop() {
    let Ok(mut c) = test_boot() else { return };
    let Some(win) = c.window.as_mut().filter(|win| win.stop_tick == 0) else { return };
    win.stop_probes();
    // Only the control thread closes admission. No queue or device wait.
    DETAIL_EPOCH.store(0, SeqCst);
    DETAIL_RECORD.store(0, Relaxed);
    win.stop_tick = now();
    // Pair the cutoff with the writer announcements used for the history
    // snapshot. History keeps accepting rows for the next window.
    std::sync::atomic::fence(SeqCst);
    if enabled(group::LOWER) {
        win.queues_at_stop = observe_queue_marks();
        lower::snapshot_stop(win.epoch);
        win.submission_drops = lower::submission_footprint()[2].saturating_sub(win.submission_drops_at_reset);
        win.queue_marks_full = STORAGE.get().unwrap().queue_overflow.load(Acquire);
    }
    let mut r = REFERENCE.get().unwrap().lock().unwrap();
    r.stop_tick = win.stop_tick;
    REFERENCE_BURST.store(0, Release);
    if let Some(sampler) = &c.sampler {
        sampler.thread().unpark();
    }
}

pub(crate) const FILE_MAGIC: [u8; 8] = *b"DSNATOBS";
pub(crate) const FILE_END: [u8; 8] = *b"OBS-DONE";
pub(crate) const PREFIX_BYTES: u64 = 48;
pub(crate) const FOOTER_BYTES: u64 = 16;
pub(crate) const SAMPLE_BYTES: u64 = 64;

pub(crate) mod incomplete {
    pub(crate) const FLIPS: u64 = 1 << 0;
    pub(crate) const LEVEL: u64 = 1 << 1;
    pub(crate) const REFERENCE: u64 = 1 << 2;
    pub(crate) const BATCH: u64 = 1 << 3;
    pub(crate) const QUEUE: u64 = 1 << 4;
    pub(crate) const DROPS: u64 = 1 << 5;
    pub(crate) const SITES: u64 = 1 << 6;
    pub(crate) const REVISION: u64 = 1 << 7;
    pub(crate) const SHARED_FRAMES: u64 = 1 << 8;
    pub(crate) const CLOCK: u64 = 1 << 9;
    pub(crate) const WATCH: u64 = 1 << 10;
    pub(crate) const COUNTER_SECTIONS: u64 = 1 << 11;
}

pub(crate) struct Header {
    pub version: u32,
    pub metadata_bytes: u64,
    pub detail_rows: u64,
    pub history_rows: u64,
    pub reference_samples: u64,
}

impl Header {
    fn size(&self) -> Option<u64> {
        let row_bytes = if self.version <= 3 { 96 } else { ROW_BYTES as u64 };
        let rows = self.detail_rows.checked_add(self.history_rows)?.checked_mul(row_bytes)?;
        let reference = self.reference_samples.checked_mul(SAMPLE_BYTES)?;
        PREFIX_BYTES.checked_add(self.metadata_bytes)?.checked_add(rows)?.checked_add(reference)?.checked_add(FOOTER_BYTES)
    }
}

/// Validate framing before the reader allocates or reads records. The file
/// must end at exactly the complete marker and its declared byte count.
pub(crate) fn read_header(file: &mut (impl Read + Seek)) -> Result<Header, String> {
    let mut prefix = [0u8; PREFIX_BYTES as usize];
    let mut footer = [0u8; FOOTER_BYTES as usize];
    let bad_io = |e: std::io::Error| e.to_string();
    let length = file.seek(SeekFrom::End(0)).map_err(bad_io)?;
    file.seek(SeekFrom::Start(0)).map_err(bad_io)?;
    file.read_exact(&mut prefix).map_err(bad_io)?;
    let version = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
    if prefix[..8] != FILE_MAGIC
        || !matches!(version, 1 | 2 | 3 | 4)
        || u32::from_le_bytes(prefix[12..16].try_into().unwrap()) != if version <= 3 { 96 } else { ROW_BYTES as u32 }
    {
        return Err("invalid native observe version or record size".into());
    }
    let word = |i: usize| u64::from_le_bytes(prefix[i..i + 8].try_into().unwrap());
    let header = Header { version, metadata_bytes: word(16), detail_rows: word(24), history_rows: word(32), reference_samples: word(40) };
    if header.size() != Some(length) {
        return Err("incomplete native observe file length".into());
    }
    file.seek(SeekFrom::Start(length - FOOTER_BYTES)).map_err(bad_io)?;
    file.read_exact(&mut footer).map_err(bad_io)?;
    if footer[..8] != FILE_END || u64::from_le_bytes(footer[8..].try_into().unwrap()) != length {
        return Err("incomplete native observe file footer".into());
    }
    file.seek(SeekFrom::Start(PREFIX_BYTES)).map_err(bad_io)?;
    Ok(header)
}

fn write_words(file: &mut impl Write, words: &[u64]) -> std::io::Result<()> {
    for word in words {
        file.write_all(&word.to_le_bytes())?;
    }
    Ok(())
}

fn write_bytes(file: &mut impl Write, bytes: &[u8]) -> std::io::Result<()> {
    write_words(file, &[bytes.len() as u64])?;
    file.write_all(bytes)
}

impl Drops {
    fn fields(&self) -> [u64; 5] {
        [&self.no_writer, &self.no_page, &self.reentrant, &self.definition, &self.no_id].map(|n| n.load(Relaxed))
    }

    fn clear(&self) {
        for count in [&self.no_writer, &self.no_page, &self.reentrant, &self.definition, &self.no_id] {
            count.store(0, Relaxed);
        }
    }
}

impl Bank {
    fn clear(&self) {
        let count = self.next.swap(0, Relaxed).min(self.pages.len());
        for page in &self.pages[..count] {
            page.committed.store(0, Relaxed);
        }
        self.drops.clear();
    }
}

struct Prefixes<'a> {
    bank: &'a Bank,
    counts: Vec<usize>,
    watched: Vec<Row>,
    writers: [(u64, u64); WRITERS],
    rows: u64,
}

impl<'a> Prefixes<'a> {
    fn capture(bank: &'a Bank, cutoff: u64, include: bool) -> Self {
        let limit = if include { bank.next.load(Relaxed).min(bank.pages.len()) } else { 0 };
        let mut p = Self { bank, counts: Vec::with_capacity(limit), watched: Vec::new(), writers: [(0, 0); WRITERS], rows: 0 };
        for page in &bank.pages[..limit] {
            let mut writer = None;
            let mut rows = 0;
            for row in page.prefix().take_while(|r| r.tick <= cutoff) {
                writer = Some(row.writer as usize);
                rows += 1;
            }
            if let Some(writer) = writer {
                p.writers[writer].0 += rows as u64;
                p.writers[writer].1 += 1;
            }
            p.counts.push(rows);
            p.rows += rows as u64;
        }
        p
    }

    fn watched(bank: &'a Bank, mut rows: Vec<Row>) -> Self {
        rows.sort_unstable_by_key(|r| (r.writer, r.id & 0xffff_ffff));
        let mut writers = [(0u64, 0u64); WRITERS];
        for row in &rows {
            writers[row.writer as usize].0 += 1;
        }
        for (rows, pages) in &mut writers {
            *pages = rows.div_ceil(PAGE_ROWS as u64);
        }
        Self { bank, counts: Vec::new(), rows: rows.len() as u64, watched: rows, writers }
    }

    fn rows(&self) -> impl Iterator<Item = Row> + '_ {
        self.bank.pages.iter().zip(&self.counts).flat_map(|(page, &n)| page.prefix().take(n))
            .chain(self.watched.iter().copied())
    }

    fn write<W: Write>(&self, file: &mut W) -> std::io::Result<()> {
        for row in self.rows() {
            file.write_all(&row.encode())?;
        }
        Ok(())
    }
}

fn working_set_peak() -> u64 {
    use windows_sys::Win32::System::{
        ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::GetCurrentProcess,
    };
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of_val(&counters) as u32;
    counters.cb = size;
    if unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } == 0 {
        U
    } else {
        counters.PeakWorkingSetSize as u64
    }
}

fn bracket_miss(a: Sample, b: Sample, flip: super::flightrec::AcceptedFlip, frequency: u64) -> u64 {
    if !(a.sequence().and_then(|n| n.checked_add(1)) == Some(flip.sequence)
        && b.sequence() == Some(flip.sequence)
        && a.tick_before <= a.tick_after && a.tick_after <= flip.tick
        && flip.tick <= b.tick_before && b.tick_before <= b.tick_after
        && a.tick_after < b.tick_before)
    {
        return 8;
    }
    if a.counts != b.counts {
        return 7;
    }
    if u128::from(b.tick_after - a.tick_before) * 1_000_000 > u128::from(frequency) * u128::from(REF_GAP_US) {
        return 9;
    }
    0
}

#[derive(Default)]
struct Bounds {
    first: u64,
    last: u64,
    trailing: u64,
    first_tick: u64,
    last_tick: u64,
    trailing_tick: u64,
    intervals: u64,
}

impl Bounds {
    fn from_cp() -> Self {
        Self {
            first: FIRST_FLIP.load(Relaxed), last: LAST_FLIP.load(Relaxed), trailing: TRAIL_FLIP.load(Relaxed),
            first_tick: FIRST_TICK.load(Relaxed), last_tick: LAST_TICK.load(Relaxed), trailing_tick: TRAIL_TICK.load(Relaxed),
            intervals: u64::from(FLIP_COUNT.load(Relaxed).saturating_sub(1).min(REQUESTED.load(Relaxed))),
        }
    }

    fn from_reference(win: &Window, reference: &Reference) -> Self {
        let mut bounds = Self { first: U, last: U, trailing: U, ..Self::default() };
        let Some(base) = win.reset_sequence else { return bounds };
        let accepted = |role: usize| {
            let sequence = base + 1 + role as u64;
            reference.brackets[role].accepted.or_else(|| super::flightrec::accepted(sequence))
                .filter(|f| f.tick >= win.reset_tick && f.tick <= win.stop_tick)
        };
        if let Some(first) = accepted(0) {
            (bounds.first, bounds.first_tick) = (first.sequence, first.tick);
        }
        if let Some(last) = accepted(8) {
            (bounds.last, bounds.last_tick) = (last.sequence, last.tick);
        }
        if let Some(guard) = accepted(9) {
            (bounds.trailing, bounds.trailing_tick) = (guard.sequence, guard.tick);
        }
        bounds.intervals = (1..9).filter(|&role| accepted(role - 1).is_some() && accepted(role).is_some()).count() as u64;
        bounds
    }

}

struct QueueEvidence {
    flags: BTreeMap<u64, u64>,
    incomplete: u64,
}

fn queue_cut_rows(win: &Window, rows: &mut Vec<[u64; 8]>) {
    let mut cuts = BTreeMap::new();
    for (side, values) in [&win.queues_at_reset, &win.queues_at_stop].into_iter().enumerate() {
        for &(q, submit, done) in values {
            let row = cuts.entry(q).or_insert([4, u64::from(q), U, U, U, U, 0, 0]);
            row[2 + side * 2..4 + side * 2].copy_from_slice(&[submit, done]);
        }
    }
    rows.extend(cuts.into_values());
}

fn queue_cuts(rows: &[[u64; 8]]) -> u64 {
    let tallies = rows.iter().filter(|r| r[0] == 0).map(|r| (r[1], r)).collect::<BTreeMap<_, _>>();
    let endings = rows.iter().filter(|r| r[0] == 3).map(|r| ((r[1], r[2]), r)).collect::<BTreeMap<_, _>>();
    let extents = rows.iter().filter(|r| r[0] == 4).map(|r| (r[1], r)).collect::<BTreeMap<_, _>>();
    let mut flags = 0;
    for &[_, queue, begin_submit, begin_done, end_submit, end_done, _, _] in extents.values().copied() {
        let born = begin_submit == U && begin_done == U;
        let (begin_submit, begin_done) = if born { (0, 0) } else { (begin_submit, begin_done) };
        if end_submit == U || end_done == U || begin_submit == U || begin_done == U
            || begin_done > begin_submit || end_done > end_submit || begin_submit > end_submit || begin_done > end_done
        {
            flags |= incomplete::QUEUE;
            continue;
        }
        let changed = born || begin_submit != end_submit || begin_done != end_done || begin_submit != begin_done;
        if changed && tallies.get(&queue).is_none_or(|r| {
            end_submit - begin_submit != r[2].saturating_add(r[3]) || end_done - begin_done != r[6]
        }) {
            flags |= incomplete::QUEUE;
        }
    }
    if tallies.keys().any(|queue| *queue != U - 1 && !extents.contains_key(queue)) {
        flags |= incomplete::QUEUE;
    }
    for &[_, queue, role, members, groups, discard, complete, failed] in rows.iter().filter(|r| r[0] == 2) {
        if (queue == U - 1 || role == 11) && members != 0 {
            flags |= incomplete::QUEUE;
        }
        if (1..=8).contains(&role) && endings.get(&(queue, role)).is_none_or(|r| {
            r[4] != groups || [discard, complete, failed, r[3]].into_iter().try_fold(0u64, u64::checked_add) != Some(members)
        }) {
            flags |= incomplete::BATCH;
        }
    }
    flags
}

fn queue_evidence(win: &Window, detail: &Prefixes<'_>) -> QueueEvidence {
    // Queue flags: registered at reset, registered at stop, observed submit,
    // observed root, observed batch.
    let mut flags = BTreeMap::new();
    for &(queue, _, _) in &win.queues_at_reset {
        *flags.entry(u64::from(queue)).or_insert(0) |= 1;
    }
    for &(queue, submitted, done) in &win.queues_at_stop {
        let flag = flags.entry(u64::from(queue)).or_insert(0);
        *flag |= 2;
        if let Some(&(_, first_submit, first_done)) = win.queues_at_reset.iter().find(|q| q.0 == queue) {
            if submitted != first_submit || done != first_done || first_submit != first_done {
                *flag |= 32;
            }
        } else {
            *flag |= 32;
        }
    }

    let mut incomplete = 0;
    for row in detail.rows() {
        if row.tag == Tag::Submit as u16 {
            *flags.entry(row.w[0]).or_insert(0) |= 4;
        } else if row.tag == Tag::Root as u16 {
            *flags.entry(row.w[0]).or_insert(0) |= 8;
        } else if row.tag == Tag::Batch as u16 {
            *flags.entry(row.w[2]).or_insert(0) |= 16;
        }
    }
    if flags.contains_key(&U) {
        incomplete |= incomplete::QUEUE;
    }
    QueueEvidence { flags, incomplete }
}

fn status_words(status: &Option<StatusSample>) -> [u64; 19] {
    let mut fields = [U; 19];
    fields[0] = 0;
    if let Some(s) = status {
        fields[..3].copy_from_slice(&[1, s.draw, s.dispatch]);
        fields[3..11].copy_from_slice(&s.before.fields());
        fields[11..].copy_from_slice(&s.after.fields());
    }
    fields
}

fn status_consistent(status: &Option<StatusSample>) -> bool {
    status.as_ref().is_some_and(|s| {
        (s.before.counts[2]..=s.after.counts[2]).contains(&s.draw)
            && (s.before.counts[3]..=s.after.counts[3]).contains(&s.dispatch)
    })
}

/// Metadata in version 1 follows the order written here. All metadata scalars
/// and lengths are u64. Strings are byte count followed by UTF-8 bytes.
/// Each section count precedes its fixed-width records.
fn metadata(
    control: &Control, win: &Window, bounds: &Bounds, detail: &Prefixes<'_>,
    history: &Prefixes<'_>, reference: &Reference, watch: Option<&watch::Snapshot>,
) -> std::io::Result<Vec<u8>> {
    let mut data = Vec::new();
    let queues = queue_evidence(win, detail);
    let detail_drops = if win.effective & group::PRODUCERS == 0 { [0; 5] } else { detail.bank.drops.fields() };
    let history_drops = if win.effective & group::PRODUCERS == 0 { [0; 5] } else { history.bank.drops.fields() };
    let sites = crate::titlefix::native_sites().unwrap_or(&[]);
    let candidate_count = reference.brackets[..9].iter().filter(|b| b.reason == 0).count() as u64;
    let storage = STORAGE.get().unwrap();
    let [submission_slots, submission_bytes, _] = lower::submission_footprint();
    let capacity = lower::capacity_rows(win.epoch);
    let mut cohorts = lower::queue_rows(win.epoch);
    let have_cohorts = !capacity.is_empty();
    if have_cohorts {
        queue_cut_rows(win, &mut cohorts);
    }
    let payload = CounterPayload {
        capacity: have_cohorts.then(|| {
            let lost = capacity.iter().filter(|r| r[0] == 1).map(|r| r[2]).sum();
            (lost, capacity)
        }),
        queues: have_cohorts.then(|| (0, cohorts)),
        spans: (win.effective & group::UPPER != 0).then(|| {
            (span::losses().saturating_sub(win.span_loss_at_reset), span::snapshot(win.epoch))
        }),
        population: (win.effective & group::LOWER != 0).then(|| population::snapshot(win.epoch)),
        watches: watch.map(|w| {
            let mut rows = w.slots.clone();
            let mut lifecycle = [0; 12];
            lifecycle[0] = 2;
            lifecycle[1..10].copy_from_slice(&w.lifecycle);
            rows.push(lifecycle);
            (w.slots.iter().map(|r| r[9]).sum::<u64>() + w.lifecycle[8], rows)
        }),
        ..CounterPayload::default()
    };
    let mut flags = queues.incomplete;
    if let Some((_, cohorts)) = &payload.queues {
        flags |= queue_cuts(cohorts);
    }
    if payload.losses() != 0 {
        flags |= incomplete::DROPS;
    }
    if win.queue_marks_full {
        flags |= incomplete::QUEUE | incomplete::DROPS;
    }
    if win.submission_drops != 0 {
        flags |= incomplete::DROPS;
    }
    if win.reset_sequence.is_none() {
        flags |= incomplete::SHARED_FRAMES;
    }
    if bounds.intervals != u64::from(win.flips) || bounds.trailing == U || win.reset_tick == 0 || win.report_tick < bounds.trailing_tick || win.report_tick == 0 {
        flags |= incomplete::FLIPS;
    }
    if win.invalid_level {
        flags |= incomplete::LEVEL;
    }
    if win.level != 0 && win.mask == 0 {
        let complete_watches = watch.is_some_and(|w| {
            (0..4).all(|example| {
                w.slots.iter().any(|s| s[0] == HISTORY as u64 && s[2] == example && s[7] == 1 && s[8] == 0)
                    && w.slots.iter().any(|s| s[0] == DETAIL as u64 && s[2] == example && s[7] == 1 && s[8] == 0)
            })
        });
        if !complete_watches {
            flags |= incomplete::WATCH;
        }
        if payload.missing(win.effective, win.level) != 0 {
            flags |= incomplete::COUNTER_SECTIONS;
        }
    }
    if !reference.ended || (!win.quiet && (candidate_count <= u64::from(win.flips)
        || !status_consistent(&win.pre_status) || !status_consistent(&win.post_status))) {
        flags |= incomplete::REFERENCE;
    }
    if detail_drops.into_iter().chain(history_drops).chain([reference.dropped, control.dropped_changes]).any(|n| n != 0) {
        flags |= incomplete::DROPS;
    }
    if win.level != 0 && (sites.is_empty() || sites.iter().any(|s| !s.installed || s.actual_hash != Some(s.expected_hash))) {
        flags |= incomplete::SITES;
    }
    if control.revision_kind == 0 {
        flags |= incomplete::REVISION;
    }
    if control.frequency == 0 {
        flags |= incomplete::CLOCK;
    }

    write_words(&mut data, &[
        control.frequency, control.boot_tick, u64::from(control.pid), boot_level(),
        u64::from(win.epoch), win.level, u64::from(win.flips), bounds.intervals,
        win.reset_tick, win.report_tick, win.stop_tick, bounds.first, bounds.last, bounds.trailing,
        bounds.first_tick, bounds.last_tick, bounds.trailing_tick, flags,
        (DETAIL_PAGES * PAGE_ROWS * ROW_BYTES) as u64, (HISTORY_PAGES * PAGE_ROWS * ROW_BYTES) as u64,
        REF_CAPACITY as u64 * SAMPLE_BYTES, working_set_peak(),
        REF_US, REF_GAP_US, super::tune::cmd_trim() as u64, candidate_count, control.revision_kind,
    ])?;
    write_bytes(&mut data, win.label.as_bytes())?;
    write_bytes(&mut data, control.revision.as_bytes())?;
    write_bytes(&mut data, control.build.as_bytes())?;
    write_words(&mut data, &detail_drops)?;
    write_words(&mut data, &history_drops)?;
    write_words(&mut data, &[reference.dropped, control.dropped_changes])?;

    write_words(&mut data, &[queues.flags.len() as u64])?;
    for (queue, evidence) in queues.flags {
        write_words(&mut data, &[queue, evidence])?;
    }

    write_words(&mut data, &[WRITERS as u64])?;
    for (i, (d, h)) in detail.writers.iter().zip(&history.writers).enumerate() {
        write_words(&mut data, &[i as u64, d.0, d.1, h.0, h.1])?;
    }

    write_words(&mut data, &[control.changes.len() as u64])?;
    for change in &control.changes {
        write_words(&mut data, &[change.before, change.after, change.level, u64::from(change.history_epoch)])?;
    }

    write_words(&mut data, &[sites.len() as u64])?;
    for site in sites {
        write_words(&mut data, &[
            site.rva, site.checked_bytes as u64, site.expected_hash, site.actual_hash.unwrap_or(U),
            site.installed as u64, site.legacy_selected as u64,
        ])?;
    }
    write_words(&mut data, &status_words(&win.pre_status))?;
    write_words(&mut data, &status_words(&win.post_status))?;
    write_words(&mut data, &[win.reset_sequence.unwrap_or(U), reference.burst_cycles, BOUNDARY_COUNT as u64])?;
    for (role, bracket) in reference.brackets.iter().enumerate() {
        let sequence = win.reset_sequence.and_then(|seq| seq.checked_add(1 + role as u64)).unwrap_or(U);
        let mut fields = [U; 14];
        fields[0] = role as u64;
        fields[1] = sequence;
        fields[13] = if win.quiet { 6 } else { bracket.reason };
        let accepted = bracket.accepted.or_else(|| super::flightrec::accepted(sequence))
            .filter(|f| f.sequence == sequence && f.tick >= win.reset_tick && f.tick <= win.stop_tick);
        if let Some(f) = accepted {
            let receipt = f.receipt;
            fields[2..8].copy_from_slice(&[
                u64::from(super::GFX), f.submission, f.tick, receipt.ticket.unwrap_or(U),
                receipt.display_ordinal, receipt.generation,
            ]);
            if let Some(p) = super::flightrec::presentation(receipt.display_ordinal).filter(|p| p.generation == receipt.generation) {
                fields[8] = p.tick;
                fields[9] = if p.shown == 0 { U } else { p.shown };
            }
            if !win.quiet {
                fields[10..13].copy_from_slice(&[bracket.sample_indices[0], bracket.sample_indices[1], bracket.width]);
            }
        } else {
            fields[13] = 3;
        }
        write_words(&mut data, &fields)?;
    }
    for status in [&win.pre_status, &win.post_status] {
        for kind in 0..2 {
            if let Some(cut) = status.as_ref().and_then(|s| s.audit.as_ref()) {
                let a = &cut.before[kind];
                write_words(&mut data, &[1, cut.precise as u64, a.rows.len() as u64])?;
                for row in &a.rows {
                    write_words(&mut data, row)?;
                }
                write_words(&mut data, &[a.logical.len() as u64])?;
                for row in &a.logical {
                    write_words(&mut data, row)?;
                }
            } else {
                write_words(&mut data, &[0, 0, 0, 0])?;
            }
        }
    }
    let (probe_bytes, probe_control) = probe::allocation();
    let counter_bytes = (execution::account_bytes() + population::bytes() + std::mem::size_of_val(&storage.writers) + probe_bytes
        + watch::bytes() + span::bytes()) as u64;
    let storage_control = (std::mem::size_of::<Storage>() - std::mem::size_of_val(&storage.writers)
        + (DETAIL_PAGES + HISTORY_PAGES) * std::mem::size_of::<Page>()
        + std::mem::size_of::<Control>() + control.changes.capacity() * std::mem::size_of::<LevelChange>() + probe_control) as u64;
    write_words(&mut data, &[
        control.series as u64, win.mask, win.effective.into(), win.quiet as u64,
        counter_bytes, submission_slots, submission_bytes, win.submission_drops, storage_control,
    ])?;
    write_words(&mut data, &[WRITERS as u64, execution::SOURCE_SLOTS as u64])?;
    for writer in &storage.writers {
        for kind in &writer.caller_counts {
            write_words(&mut data, &kind.each_ref().map(|n| n.load(Relaxed)))?;
        }
    }
    write_counter_sections(&mut data, win, control.series, entry_boot(), probe_bytes, &payload)?;
    Ok(data)
}

#[derive(Default)]
struct CounterPayload {
    spans: Option<(u64, Vec<[u64; 12]>)>,
    capacity: Option<(u64, Vec<[u64; 8]>)>,
    queues: Option<(u64, Vec<[u64; 8]>)>,
    population: Option<(u64, Vec<[u64; population::WIDTH]>)>,
    repeats: Option<(u64, Vec<[u64; 12]>)>,
    watches: Option<(u64, Vec<[u64; 12]>)>,
}

impl CounterPayload {
    fn missing(&self, effective: u32, level: u64) -> u64 {
        let lower = effective & group::LOWER != 0;
        let span = effective & group::UPPER != 0;
        let watch = effective & (group::RESOURCES | group::HISTORY) != 0;
        u64::from(span && self.spans.is_none())
            | (u64::from(lower && self.capacity.is_none()) << 1)
            | (u64::from(lower && self.queues.is_none()) << 2)
            | (u64::from(lower && (self.population.is_none() || level == 2 && self.repeats.is_none())) << 3)
            | (u64::from(watch && self.watches.is_none()) << 4)
    }

    fn losses(&self) -> u64 {
        [
            self.spans.as_ref().map(|s| s.0), self.capacity.as_ref().map(|s| s.0),
            self.queues.as_ref().map(|s| s.0), self.population.as_ref().map(|s| s.0),
            self.repeats.as_ref().map(|s| s.0), self.watches.as_ref().map(|s| s.0),
        ].into_iter().flatten().sum()
    }
}

fn write_optional_rows<const N: usize>(data: &mut Vec<u8>, section: &Option<(u64, Vec<[u64; N]>)>, selected: bool) -> std::io::Result<()> {
    match section {
        Some((lost, rows)) if selected => {
            write_words(data, &[1, *lost, rows.len() as u64])?;
            for row in rows {
                write_words(data, row)?;
            }
        }
        None => write_words(data, &[if selected { U } else { 0 }])?,
        Some(_) => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unselected native counter section")),
    }
    Ok(())
}

fn write_counter_sections(data: &mut Vec<u8>, win: &Window, series: Series, entry_boot: bool, probe_bytes: usize, payload: &CounterPayload) -> std::io::Result<()> {
    let selected = win.window_probe().or_else(|| {
        entry_boot.then(|| scheduled_preflight(series, win.label)).flatten()
    });
    write_words(data, &[payload.missing(win.effective, win.level), u64::from(entry_boot), probe_bytes as u64, selected.map_or(0, |k| k as u64)])?;
    if let Some(counts) = selected.and_then(probe::snapshot) {
        write_words(data, &[1, counts.kind as u64, counts.origin, counts.cut, u64::from(counts.complete),
            counts.unassigned, counts.boundary, counts.writers, BOUNDARY_COUNT as u64])?;
        for (bin, totals) in counts.bins.iter().enumerate() {
            write_words(data, &[bin as u64])?;
            write_words(data, totals)?;
        }
    } else {
        write_words(data, &[if selected.is_some() { U } else { 0 }])?;
    }
    for status in [&win.pre_status, &win.post_status] {
        let Some(cut) = status.as_ref().and_then(|s| s.audit.as_ref()) else {
            write_words(data, &[0])?;
            continue;
        };
        write_words(data, &[1, u64::from(cut.enable_epoch), cut.value[0], cut.value[1], u64::from(cut.precise)])?;
        for kind in 0..2 {
            let before = &cut.before[kind];
            let after = &cut.after[kind];
            write_words(data, &[WRITERS as u64])?;
            for (left, right) in before.versions.iter().zip(&after.versions) {
                write_words(data, left)?;
                write_words(data, right)?;
            }
            write_words(data, &[after.rows.len() as u64])?;
            for row in &after.rows {
                write_words(data, row)?;
            }
            write_words(data, &[after.logical.len() as u64])?;
            for row in &after.logical {
                write_words(data, row)?;
            }
        }
    }
    let lower = win.effective & group::LOWER != 0;
    write_optional_rows(data, &payload.spans, win.effective & group::UPPER != 0)?;
    write_optional_rows(data, &payload.capacity, lower)?;
    write_optional_rows(data, &payload.queues, lower)?;
    write_optional_rows(data, &payload.population, lower)?;
    write_optional_rows(data, &payload.repeats, lower && win.level == 2)?;
    write_optional_rows(data, &payload.watches, win.effective & (group::RESOURCES | group::HISTORY) != 0)?;
    Ok(())
}

fn quiescent(storage: &Storage, win: &Window) -> bool {
    FLIP_ACTIVE.load(SeqCst) != win.epoch
        && storage.banks[DETAIL].claiming.load(SeqCst) == 0
        && (win.level == 0 || storage.banks[HISTORY].claiming.load(SeqCst) == 0)
        && storage.writers.iter().all(|writer| {
            writer.live[DETAIL].load(SeqCst) != win.epoch
                && writer.scope.load(SeqCst) != win.epoch
                && (win.level == 0 || writer.live[HISTORY].load(SeqCst) == 0)
        })
}

fn publish(
    dir: &Path, control: &Control, win: &Window, detail: &Prefixes<'_>,
    history: &Prefixes<'_>, reference: &Reference, watch: Option<&watch::Snapshot>,
) -> Result<PathBuf, String> {
    let bounds = if win.reset_sequence.is_some() { Bounds::from_reference(win, reference) } else { Bounds::from_cp() };
    let to_error = |e: std::io::Error| e.to_string();
    let metadata = metadata(control, win, &bounds, detail, history, reference, watch).map_err(to_error)?;
    let header = Header {
        version: WIRE_VERSION, metadata_bytes: metadata.len() as u64, detail_rows: detail.rows, history_rows: history.rows,
        reference_samples: reference.samples.len() as u64,
    };
    let bytes = header.size().ok_or_else(|| "native observe file length overflow".to_string())?;
    std::fs::create_dir_all(dir).map_err(to_error)?;
    let stem = format!("native-{}-{}-{}-{}", control.pid, control.boot_tick, win.epoch, win.label);
    let temp = dir.join(format!("{stem}.partial"));
    let path = dir.join(format!("{stem}.obs"));
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp).map_err(to_error)?;
    let written = (|| -> std::io::Result<()> {
        let mut file = BufWriter::with_capacity(256 * 1024, file);
        file.write_all(&FILE_MAGIC)?;
        file.write_all(&header.version.to_le_bytes())?;
        file.write_all(&(ROW_BYTES as u32).to_le_bytes())?;
        write_words(&mut file, &[header.metadata_bytes, header.detail_rows, header.history_rows, header.reference_samples])?;
        file.write_all(&metadata)?;
        detail.write(&mut file)?;
        history.write(&mut file)?;
        for sample in &reference.samples {
            write_words(&mut file, &sample.fields())?;
        }
        file.write_all(&FILE_END)?;
        write_words(&mut file, &[bytes])?;
        file.flush()?;
        file.get_ref().sync_all()
    })();
    let published = written.and_then(|_| std::fs::rename(&temp, &path));
    if let Err(e) = published {
        let _ = std::fs::remove_file(&temp);
        return Err(e.to_string());
    }
    Ok(path)
}

pub(crate) struct DumpRequest {
    pub(crate) label: &'static str,
    pub(crate) epoch: u32,
    requested: std::time::Instant,
}

#[cfg(test)]
impl DumpRequest {
    fn fixture(label: &'static str, epoch: u32) -> Self {
        Self { label, epoch, requested: std::time::Instant::now() }
    }
}

pub(crate) enum DumpProgress {
    Closing,
    Published(PathBuf),
    Failed(String),
}

// None is a receipt for the last armed epoch, which already published.
pub(crate) fn request_dump() -> Result<Option<DumpRequest>, String> {
    let c = test_boot()?;
    stopped_request(&c)
}

fn stopped_request(c: &Control) -> Result<Option<DumpRequest>, String> {
    match c.window.as_ref() {
        Some(win) if win.stop_tick != 0 => Ok(Some(DumpRequest {
            label: win.label,
            epoch: win.epoch,
            requested: std::time::Instant::now(),
        })),
        None if c.published_epoch == Some(c.epoch) => Ok(None),
        _ => Err("native stop is required before dump".into()),
    }
}

pub(crate) fn try_dump(dir: Option<&Path>, request: &DumpRequest) -> DumpProgress {
    let Some(dir) = dir else { return DumpProgress::Failed("run directory is unavailable".into()) };
    let mut c = match test_boot() {
        Ok(c) => c,
        Err(e) => return DumpProgress::Failed(e),
    };
    let Some(win) = c.window.as_ref().filter(|w| w.stop_tick != 0 && w.epoch == request.epoch) else {
        return DumpProgress::Failed("the requested stopped epoch is unavailable".into());
    };
    if request.requested.elapsed() >= std::time::Duration::from_secs(5) {
        return DumpProgress::Failed("timed out waiting for capture producers to close".into());
    }
    let storage = STORAGE.get().unwrap();
    if !quiescent(storage, win) {
        return DumpProgress::Closing;
    }
    let reference_state = REFERENCE.get().unwrap();
    let mut r = reference_state.lock().unwrap();
    if r.capturing {
        return DumpProgress::Closing;
    }
    // The sampler is no longer saving this window. Let it keep sampling
    // without holding its mutex while the file is serialized.
    let snapshot = Reference {
        samples: std::mem::take(&mut r.samples),
        previous: None, burst: None, brackets: r.brackets, burst_cycles: r.burst_cycles,
        stop_tick: r.stop_tick, capturing: false, end_sequence: None, ended: r.ended, dropped: r.dropped,
    };
    drop(r);
    let capture_rows = win.effective & group::PRODUCERS != 0;
    let mut watched = if win.effective & (group::RESOURCES | group::HISTORY) != 0 {
        watch::snapshot(win.epoch, win.stop_tick)
    } else {
        None
    };
    let (detail, history) = if let Some(watch) = &mut watched {
        (Prefixes::watched(&storage.banks[DETAIL], std::mem::take(&mut watch.details)),
            Prefixes::watched(&storage.banks[HISTORY], std::mem::take(&mut watch.history)))
    } else {
        (Prefixes::capture(&storage.banks[DETAIL], U, capture_rows),
            Prefixes::capture(&storage.banks[HISTORY], win.stop_tick, capture_rows))
    };
    let write_start = std::time::Instant::now();
    let result = publish(dir, &c, win, &detail, &history, &snapshot, watched.as_ref());
    reference_state.lock().unwrap().samples = snapshot.samples;
    match result {
        Ok(path) => {
            crate::info!("native dump {} epoch {} write_ms={:.3}", request.label, request.epoch, write_start.elapsed().as_secs_f64() * 1000.0);
            storage.banks[DETAIL].clear();
            watch::clear_detail();
            for writer in &storage.writers {
                for count in writer.caller_counts.iter().flatten() {
                    count.store(0, Relaxed);
                }
            }
            c.published_epoch = Some(request.epoch);
            c.window = None;
            DumpProgress::Published(path)
        }
        Err(e) => DumpProgress::Failed(e),
    }
}

#[cfg(test)]
mod control_tests {
    use super::*;

    fn sample(sequence: u64, first: u64, last: u64, counts: [u64; 4]) -> Sample {
        Sample { clock_before: 2 * sequence, clock_after: 2 * sequence, tick_before: first, tick_after: last, counts }
    }

    #[test]
    fn accepted_clock_rejects_odd_and_changing_versions() {
        let good = sample(8, 200, 201, [0; 4]);
        assert_eq!(good.sequence(), Some(8));
        assert_eq!(Sample { clock_before: 17, clock_after: 17, ..good }.sequence(), None);
        assert_eq!(Sample { clock_after: 18, ..good }.sequence(), None);
    }

    #[test]
    fn equal_qpc_keeps_the_closest_ordered_pair_even_if_decoded_dispatch_changes() {
        let receipt = super::super::flightrec::AcceptedFlip {
            sequence: 9, submission: 100, tick: 200,
            receipt: crate::hle::libs::videoout::FlipReceipt { display_ordinal: 92, generation: 1, ticket: None },
        };
        let mut prior = EdgeSamples::EMPTY;
        let mut current = EdgeSamples::EMPTY;
        prior.push(sample(8, 190, 194, [10, 20, 6, 8]));
        prior.push(sample(8, 198, 200, [10, 20, 6, 8]));
        current.push(sample(9, 200, 200, [10, 20, 6, 8]));
        current.push(sample(9, 201, 202, [10, 21, 6, 8]));
        current.push(sample(9, 203, 204, [10, 20, 6, 8]));
        let (before, after) = enclosing_samples(&prior, &current, receipt);
        let (before, after) = (before.unwrap(), after.unwrap());
        assert_eq!((before.tick_after, after.tick_before), (200, 201));
        assert_eq!(bracket_miss(before, after, receipt, 10_000_000), 7);
    }

    #[test]
    fn zero_level_and_mask_alone_have_no_native_recording() {
        let generation = super::super::tune::generation();
        initialize(0);
        assert_eq!(super::super::tune::generation(), generation);
        assert_eq!(probe::allocation(), (0, 0));
        assert_eq!(probe::emit_gate(), 0);
        assert!(!SAMPLING.load(Relaxed));
        assert_eq!(boot_level(), 0);
        assert_eq!(group::effective(0, u64::from(group::ALL)), 0);
        assert!(!enabled(group::PRODUCERS));
        assert!(!detail());
        assert!(STORAGE.get().is_none() && CONTROL.get().is_none() && REFERENCE.get().is_none());
    }

    pub(super) fn closed_window(epoch: u32) -> Window {
        Window {
            label: "A", epoch, level: 0, mask: 0, effective: 0, quiet: false, flips: 8, reset_tick: 2, reset_sequence: Some(0), report_tick: 15,
            stop_tick: 20, queues_at_reset: Vec::new(), queues_at_stop: Vec::new(),
            submission_drops_at_reset: 0, submission_drops: 0, span_loss_at_reset: 0, queue_marks_full: false, pre_status: None,
            post_status: None, invalid_level: false, preflight: None,
        }
    }

    #[test]
    fn serializes_unexercised_and_missing_preflight_separately() {
        let mut win = closed_window(1);
        let mut data = Vec::new();
        write_counter_sections(&mut data, &win, Series::Normal, false, 0, &CounterPayload::default()).unwrap();
        assert_eq!(data, [0u64; 13].map(u64::to_le_bytes).concat());
        win.label = "S";
        data.clear();
        write_counter_sections(&mut data, &win, Series::Normal, true, 4_096, &CounterPayload::default()).unwrap();
        assert_eq!(data, [0, 1, 4_096, probe::Kind::Packets as u64, U, 0, 0, 0, 0, 0, 0, 0, 0].map(u64::to_le_bytes).concat());
    }

    #[test]
    fn closing_writer_holds_later_commands_and_a_failed_sequence_cannot_resume() {
        use crate::ControlPoll;
        let storage = Storage {
            queues: [const { AtomicPtr::new(std::ptr::null_mut()) }; QUEUE_MARK_SLOTS],
            queue_overflow: AtomicBool::new(false),
            next_writer: AtomicUsize::new(0), writers: [const { Writer::new() }; WRITERS],
            banks: [Bank::new(0), Bank::new(0)],
        };
        let window = closed_window(1);
        storage.writers[0].scope.store(window.epoch, SeqCst);
        let suffix = "tune native_observe 1\nnative arm O 8\nprofile reset\nnote ak done\nquit\n";
        let mut poll = ControlPoll { dump: Some(DumpRequest::fixture("A", 1)), unread: suffix.to_owned(), ..Default::default() };
        let mut published = 0;
        let mut publish = |request: &DumpRequest| {
            assert_eq!((request.label, request.epoch), ("A", 1));
            if !quiescent(&storage, &window) {
                DumpProgress::Closing
            } else {
                published += 1;
                DumpProgress::Published(PathBuf::from("old.obs"))
            }
        };
        assert_eq!(poll.service_dump_with(&mut publish), None);
        assert_eq!(poll.unread, suffix);
        storage.writers[0].scope.store(0, SeqCst);
        assert_eq!(poll.service_dump_with(&mut publish), Some(true));
        assert_eq!(poll.service_dump_with(&mut publish), Some(true));
        assert_eq!(published, 1);
        assert!(!poll.blocked_after_dump_failure("native arm O 8"));
        assert!(!poll.blocked_after_dump_failure("profile reset"));

        poll.dump = Some(DumpRequest::fixture("A", 1));
        assert_eq!(poll.service_dump_with(|_| DumpProgress::Failed("write failed".into())), Some(false));
        assert!(poll.blocked_after_dump_failure("native arm O 8"));
        assert!(poll.blocked_after_dump_failure("native preflight hits 8"));
        assert!(poll.blocked_after_dump_failure("tune native_observe_mask 2"));
        assert!(!poll.blocked_after_dump_failure("tune native_observe_mask 0"));
        assert!(poll.blocked_after_dump_failure("profile reset"));
        assert!(poll.blocked_after_dump_failure("note ak done"));
        assert!(!poll.blocked_after_dump_failure("native dump"));
        assert!(!poll.blocked_after_dump_failure("quit"));
    }

    #[test]
    fn only_a_successful_last_epoch_can_acknowledge_repeated_end_lines() {
        let mut c = Control {
            series: Series::Undecided, epoch: 0, history_epoch: 1, frequency: 1_000_000, boot_tick: 1, pid: 1,
            build: String::new(), revision: String::new(), revision_kind: 0, changes: Vec::new(),
            dropped_changes: 0, sampler: None, window: None, published_epoch: None,
        };
        assert!(stopped_request(&c).is_err());
        c.epoch = 1;
        c.window = Some(closed_window(1));
        for _ in 0..2 {
            let request = stopped_request(&c).unwrap().unwrap();
            assert_eq!((request.label, request.epoch), ("A", 1));
        }
        c.window = None;
        c.published_epoch = Some(1);
        assert!(stopped_request(&c).unwrap().is_none());
        assert!(stopped_request(&c).unwrap().is_none());
        c.epoch = 2;
        let mut later = closed_window(2);
        later.stop_tick = 0;
        c.window = Some(later);
        assert!(stopped_request(&c).is_err());
    }
}
