//! The per-draw depth clip stamp: PA_CLIP_CNTL bits 26..27 (context register
//! 0x204) at each draw, folded from the words the game wrote, in submission
//! order. The old core never supplies a value here; it is only compared.
//!
//! Every HLE `emit` extends a per-command-buffer coverage run, hashes the words
//! it wrote into that run, and pushes a receipt for the packets that can touch
//! register 0x204. At `prepare` the words of every run are read again and checked
//! against the run's hash; a run that differs (the title edited a packet in place)
//! is decoded header by header like the raw words outside the runs (the title
//! writes PM4 inline). A packet form that cannot be proven is refused by name, never guessed.
//!
//! The run hash is a wrapping sum over the words of `term(address, word)`, where
//! `term` is one multiply and one xor-shift of the word keyed by its address. It
//! is not cryptographic: the edits it guards against are the title's own writes,
//! not an adversary. It is cheap on both sides (one multiply per word, no
//! dependency between words, so it pipelines), it extends as a run grows without
//! knowing the run's length, and one changed word always changes the sum.
//!
//! Every packet that writes memory is kept as a write target, in submission order: the graphics
//! entries that were folded, the graphics entries that were refused (their words are walked once for the
//! targets only), and the compute queues' entries (walked the same way). A word the stamp reads later that
//! an earlier packet wrote is refused. An entry whose words cannot be read or walked, or that runs words
//! the fold never read (an indirect buffer, a branch, a rewind), makes the write set unknown and every
//! later entry is refused (`clip_stamp_writes_unknown`) until the next arm. At first use the guest words
//! a walk's values rest on (each SET's value word, each 0x9F block) are read again, so a write by
//! anything that ran in between, the title's CPU included, shows as `clip_governing_changed_at_use`.
//! Shader stores are not in the stream. Every draw and dispatch ordered before a lookup (in its entry, in the entries
//! before it, in submissions not proven complete) is asked what it can write (`reach.rs`); unless every one is
//! proven to write nothing the stamp can reread, the lookup refuses (`shader_write_unknown`).
//! The list covers submissions made before the arm (each queue's count at arm, and any prepared before it and
//! applied after it), and compute entries that write memory with or without a dispatch. A lookup made while the
//! command processor is past a label wait or held refuses (`clip_stamp_past_wait`), and so does one made while a
//! worker command processor records a chunk of a held or gated run (`clip_stamp_held_run`). A gap in the graphics
//! sequence lists the missing submissions as unlisted (replay enqueues without applying, and starting a replay
//! stops the stamp). A CONTEXT_CONTROL that enables shadowing refuses (`clip_stamp_shadowing`).
//! `clip_stamp_diag` (off) keeps the legacy diagnostic row with zero comparisons.
//!
//! No lock is taken on the emit or hook paths, and none from a mapping change.
//! The fold state is only touched from `apply`, under the graphics queue lock.

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Arc, OnceLock};

use parking_lot::{Mutex, RwLock};

use super::indirect::{self, BlockRefusal, CLIP_REGISTER, PairBlock};
use crate::gpu::flightrec;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use crate::mem::{GuestCopyError, MAP_GEN, copy_checked_walk};

#[cfg(test)]
pub(in crate::gpu) mod keyseam;
#[cfg(not(test))]
mod keyseam;
pub(in crate::gpu) mod reach;
pub(in crate::gpu) mod sw;
mod split;
/// agc_cmd.rs names it from outside `crate::gpu` for its header patch writers (one re-export, no new logic).
pub(crate) use sw::PatchField;
#[allow(dead_code)] // The submit, producer and use owners wire the proof adapters.
pub(in crate::gpu) mod ue;
/// The words of one HLE graphics submit, as the title passed them (`ue::serial`): the HLE handlers name it from `hle`.
pub(crate) use ue::serial::GameCall;
#[allow(dead_code)] // Packet, lifecycle and native receipt hooks are wired at lane integration.
pub(in crate::gpu) mod pw;

const SLOTS: usize = 1024;
const BY_BASE: usize = 2048;
const PROBES: usize = 16;
const RUNS: usize = 64;
const RECEIPTS: usize = 512;
const HOOKS: usize = 32;
/// Draws and dispatches kept per command buffer at emit; past it the buffer's draws cannot be listed.
const DRAWS: usize = if cfg!(test) { 8 } else { 512 };
const STACK: usize = 16;
const HEAD_WORDS: usize = 16;
const RETRIES: usize = 3;
/// Earlier entries one lookup visits for their draws; past it the lookup refuses.
const REACH_HOPS: u32 = 4096;
const BIT22: u32 = 1 << 22;
const GAP_CHUNK_WORDS: usize = 1 << 18;
const GAP_LIMIT_BYTES: u64 = 64 << 20;
/// The words of an entry are hashed per chunk of this many bytes (the unit of the per-draw recheck).
const CHUNK_SHIFT: u32 = 7;
const CHUNK_BYTES: u64 = 1 << CHUNK_SHIFT;
/// Indirect buffers, branches and jumps are followed to this depth, and for this many words in all per entry.
const MAX_DEPTH: u32 = 8;
const MAX_CHAIN_WORDS: u64 = 1 << 18;
// A key carries the whole call path the buffers are followed through.
const _: () = assert!(reach::PATH as u32 >= MAX_DEPTH);
/// Entries kept linked behind the newest one (the reach of a value's origin); past it the origin is lost.
const TRAIL: u32 = 8192;
/// Memory writes kept from accepted entries (disjoint ranges); past it no table can be proven.
const WRITE_RANGES: usize = 4096;
const KEY_STEP: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX: u64 = 0xd6e8_feb8_6659_fd93;
/// The clip bits the native pass assumes (the guest's closed window).
const NATIVE_BITS: u8 = 1;

macro_rules! refusals {
    ($($variant:ident = $name:literal,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(in crate::gpu) enum StampRefusal { $($variant,)* }

        impl StampRefusal {
            pub(in crate::gpu) const ALL: &'static [StampRefusal] = &[$(Self::$variant,)*];

            pub(in crate::gpu) fn name(self) -> &'static str {
                let fixed = match self { $(Self::$variant => $name,)* };
                self.named_name().unwrap_or(fixed)
            }
        }
    };
}

refusals! {
    Unseeded = "clip_stamp_unseeded",
    Default = "clip_stamp_default",
    Bit22 = "clip_stamp_bit22",
    SequenceGap = "clip_stamp_sequence_gap",
    Mapping = "clip_stamp_mapping",
    PopEmpty = "clip_stamp_pop_empty",
    StackOverflow = "clip_stamp_stack_overflow",
    UnmappedEntry = "clip_stamp_unmapped_entry",
    Grown = "clip_stamp_grown",
    Resubmitted = "clip_stamp_resubmitted",
    GapMisaligned = "clip_stamp_gap_misaligned",
    HeaderChanged = "clip_stamp_header_changed",
    Predicated = "clip_stamp_predicated",
    CachedWordDiffers = "clip_cached_word_differs",
    PairUnreceipted = "clip_pair_unreceipted",
    ReceiptUnfolded = "clip_receipt_unfolded",
    PairChangedAtUse = "clip_pair_changed_at_use",
    SharedWriter = "clip_stamp_shared_writer",
    ReceiptOverflow = "clip_stamp_receipt_overflow",
    RunOverflow = "clip_stamp_run_overflow",
    Unreadable = "clip_stamp_unreadable",
    Image = "clip_stamp_image",
    RegisterWrite = "clip_stamp_register_write",
    Conditional = "clip_stamp_conditional",
    Branch = "clip_stamp_branch",
    Indirect = "clip_stamp_indirect",
    Rewind = "clip_stamp_rewind",
    HookLost = "clip_stamp_hook_lost",
    HookCapture = "clip_stamp_hook_capture",
    Unapplied = "clip_stamp_unapplied",
    TableFull = "clip_stamp_table_full",
    Mixed = "clip_stamp_mixed",
    BlockHeader = "clip_stamp_block_header",
    BlockCount = "clip_stamp_block_count",
    BlockTable = "clip_stamp_block_table",
    BlockWindow = "clip_stamp_block_window",
    MemoryWrite = "clip_stamp_memory_write",
    Type0 = "clip_stamp_type0",
    RunUnwalkable = "clip_stamp_run_unwalkable",
    WritesUnknown = "clip_stamp_writes_unknown",
    GoverningChanged = "clip_governing_changed_at_use",
    UnknownOpcode = "clip_stamp_unknown_opcode",
    ChainDepth = "clip_stamp_chain_depth",
    ChainWords = "clip_stamp_chain_words",
    StreamChanged = "clip_stream_changed_at_use",
    StretchLost = "clip_stamp_stretch_lost",
    WaitWrite = "clip_stamp_wait_write",
    ShaderWriteUnknown = "shader_write_unknown",
    PastWait = "clip_stamp_past_wait",
    ContextOp = "clip_stamp_context_op",
    BlockOffset = "clip_stamp_block_offset",
    HeldRun = "clip_stamp_held_run",
    Shadowing = "clip_stamp_shadowing",
    BindingRangeUnproven = "binding_range_unproven",
    SwSecondaryClipWrite = "sw_secondary_clip_write",
    SwSubmitBudget = "sw_submit_budget",
    // The pass owner has not committed the pass: a provisional verdict only, no final credit.
    PassUncommitted = "clip_stamp_pass_uncommitted",
    // The pass was still open when its command buffer was submitted.
    SpotPassUnclosed = "spot_pass_unclosed",
    // A withdrawal by a name the pass owner gives, when all `NAMED` places for such names are taken.
    NamedOverflow = "clip_stamp_named_overflow",
    // A withdrawal by a name the pass owner gives (`StampRefusal::named`): the name is kept in `sw::GIVEN`.
    Named0 = "clip_stamp_named_withdrawal",
    Named1 = "clip_stamp_named_withdrawal",
    Named2 = "clip_stamp_named_withdrawal",
    Named3 = "clip_stamp_named_withdrawal",
    Named4 = "clip_stamp_named_withdrawal",
    Named5 = "clip_stamp_named_withdrawal",
    Named6 = "clip_stamp_named_withdrawal",
    Named7 = "clip_stamp_named_withdrawal",
    Named8 = "clip_stamp_named_withdrawal",
    Named9 = "clip_stamp_named_withdrawal",
    Named10 = "clip_stamp_named_withdrawal",
    Named11 = "clip_stamp_named_withdrawal",
    Named12 = "clip_stamp_named_withdrawal",
    Named13 = "clip_stamp_named_withdrawal",
    Named14 = "clip_stamp_named_withdrawal",
    Named15 = "clip_stamp_named_withdrawal",
}

impl StampRefusal {
    /// The refusal that carries `name` through every use of a withdrawn pass: the fixed variant of that name, or one of
    /// `NAMED` variants whose name is kept once, lock free. A full table refuses as `NamedOverflow` (still a refusal, by its own name).
    pub(in crate::gpu) fn named(name: &'static str) -> Self {
        sw::intern(name).unwrap_or(Self::NamedOverflow)
    }

    fn named_name(self) -> Option<&'static str> {
        sw::named_name((self as usize).checked_sub(Self::Named0 as usize)?)
    }

    fn from_code(code: u32) -> Option<Self> {
        code.checked_sub(1).and_then(|index| Self::ALL.get(index as usize).copied())
    }

    fn label(self) -> &'static str {
        let name = self.name();
        name.strip_prefix("clip_stamp_").or_else(|| name.strip_prefix("clip_")).unwrap_or(name)
    }
}

/// CP recording flags and the unresolved portion of the queue's native wait prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Past {
    No,
    /// Past a label wait, held, or settling a stretch (`clip_stamp_past_wait`).
    Wait,
    /// A chunk of a held or gated run, recorded on a worker command processor (`clip_stamp_held_run`).
    HeldRun,
    /// The in-order execution has an unresolved wait or an unaccounted prefix.
    Dependency(pw::Dependency),
}

impl Past {
    /// The refusal a lookup made so gives, if any.
    fn refusal(self) -> Option<StampRefusal> {
        match self {
            Self::No => None,
            Self::HeldRun => Some(StampRefusal::HeldRun),
            Self::Wait | Self::Dependency(_) => Some(StampRefusal::PastWait),
        }
    }
}

impl From<bool> for Past {
    fn from(past: bool) -> Self { if past { Self::Wait } else { Self::No } }
}

impl From<BlockRefusal> for StampRefusal {
    fn from(refusal: BlockRefusal) -> Self {
        match refusal {
            BlockRefusal::Unreadable | BlockRefusal::Register(_) => Self::Unreadable,
            BlockRefusal::Header => Self::BlockHeader,
            BlockRefusal::Predicated => Self::Predicated,
            BlockRefusal::Count => Self::BlockCount,
            BlockRefusal::TableInSpan => Self::BlockTable,
            BlockRefusal::Mapping => Self::Mapping,
            BlockRefusal::Changed => Self::PairChangedAtUse,
            BlockRefusal::Offset => Self::BlockOffset,
        }
    }
}

// ---------------------------------------------------------------------------
// Packet classes: which headers can touch the clip register.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Class { Unknown, Free, ContextControl, Shader, Ctx, Load, RegLoad, Clear, Nop, WriteData, CopyData, DmaData, Cond, Indirect, Rewind, ReleaseMem, EventWrite, CondWrite, AtomicMem, Wait }

/// The PM4 opcode of ATOMIC_MEM (a GPU atomic on memory). `agc_cmd::op` does not name it and cp.rs does not
/// execute it (it logs the opcode as unhandled), but hardware does: its target is kept like any other write.
const ATOMIC_MEM: u32 = 0x1e;

/// The opcodes proven write-free: no guest memory write by the command processor and no effect on context
/// register 0x204, each by the public PM4 type-3 packet definition (the IT_* packets of the GCN/RDNA PM4 set, as in
/// the open AMD GPU driver headers `sid.h`, `cikd.h`, `soc15d.h`; the opcode values here are `agc_cmd::op`, which
/// match them). The register-setting packets write registers in the SH, UCONFIG and CONFIG spaces, never the
/// context space (offset 0x204 is context). WAIT_REG_MEM and WAIT_REG_MEM64 are not here: they are write-free only
/// for one operation (`Class::Wait`). Anything not named here, in `SHADER_WORK` or handled below by its own class
/// is `Class::Unknown`: it refuses (`clip_stamp_unknown_opcode`) and leaves the write set unknown, never taken as
/// write-free.
const WRITE_FREE: &[(u32, &str)] = &[
    (op::SET_BASE, "IT_SET_BASE: stores a base address for later indirect packets"),
    (op::INDEX_BUFFER_SIZE, "IT_INDEX_BUFFER_SIZE: stores the index count"),
    (op::SET_PREDICATION, "IT_SET_PREDICATION: sets the predicate from memory it reads"),
    (op::INDEX_BASE, "IT_INDEX_BASE: stores the index buffer address"),
    (op::INDEX_TYPE, "IT_INDEX_TYPE: sets the VGT_INDEX_TYPE register"),
    (op::NUM_INSTANCES, "IT_NUM_INSTANCES: sets the VGT_NUM_INSTANCES register"),
    (op::PFP_SYNC_ME, "IT_PFP_SYNC_ME: the prefetch parser waits for the micro engine, a sync"),
    (op::ACQUIRE_MEM, "IT_ACQUIRE_MEM: a cache flush or invalidate over a range, no data stored"),
    (op::LOAD_UCONFIG_REG, "IT_LOAD_UCONFIG_REG: reads memory into UCONFIG registers"),
    (op::LOAD_SH_REG_INDEX, "IT_LOAD_SH_REG_INDEX: reads memory into SH registers"),
    (op::SET_CONFIG_REG, "IT_SET_CONFIG_REG: writes CONFIG registers"),
    (op::SET_SH_REG_OFFSET, "IT_SET_SH_REG_OFFSET: writes SH registers"),
    (op::SET_SH_REG, "IT_SET_SH_REG: writes SH registers"),
    (op::SET_SH_REG_INDEX, "IT_SET_SH_REG_INDEX: writes SH registers"),
    (op::SET_UCONFIG_REG, "IT_SET_UCONFIG_REG: writes UCONFIG registers"),
    (op::SET_UCONFIG_REG_INDEX, "IT_SET_UCONFIG_REG_INDEX: writes UCONFIG registers"),
];

/// Draws and dispatches (the IT_DRAW_* and IT_DISPATCH_* packets): the command processor writes no guest memory for
/// them, the shaders they start may (UAV stores, counters), and the fixed-function part writes the render targets.
/// Those writes are not in the stream, and the recheck reads guest memory before this engine has run the GPU work the
/// console orders ahead of a draw, so it cannot see them. Every draw ordered before a lookup is listed and asked
/// (`reach.rs`); one that is not proven to write nothing the lookup rereads refuses it.
const SHADER_WORK: &[(u32, &str)] = &[
    (op::DRAW_INDEX_2, "IT_DRAW_INDEX_2"), (op::DRAW_INDEX_AUTO, "IT_DRAW_INDEX_AUTO"), (op::DRAW_INDEX_OFFSET_2, "IT_DRAW_INDEX_OFFSET_2"),
    (op::DRAW_INDIRECT, "IT_DRAW_INDIRECT"), (op::DRAW_INDEX_INDIRECT, "IT_DRAW_INDEX_INDIRECT"), (op::DRAW_INDIRECT_MULTI, "IT_DRAW_INDIRECT_MULTI"),
    (op::DRAW_INDEX_INDIRECT_MULTI, "IT_DRAW_INDEX_INDIRECT_MULTI"), (op::DRAW_INDEX_MULTI_AUTO, "IT_DRAW_INDEX_MULTI_AUTO"),
    (op::DISPATCH_DIRECT, "IT_DISPATCH_DIRECT"), (op::DISPATCH_INDIRECT, "IT_DISPATCH_INDIRECT"),
];

/// The private NOP operations (`[DS_MAGIC, op, ...]`) that are bookkeeping: flip, wait-safe, workloads, SH reset and
/// markers. The packet is a PM4 IT_NOP, which by its public definition has no effect (the command processor skips
/// its payload words), so the packet writes no memory and touches no register whatever the payload says. The
/// operations this engine acts on have their own kinds (context state, branch, LOD statistics) and the private
/// draw (DRAW_INDEX_MULTI_INSTANCED) is a draw: `classify` names each before this list is asked.
fn private_free(operation: u32) -> bool {
    matches!(operation, pop::FLIP | pop::WAIT_SAFE_FOR_RENDERING | pop::WORKLOADS_ACTIVE | pop::WORKLOAD_COMPLETE
        | pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER | pop::ACB_RESET)
}

const CLASS: [Class; 256] = {
    let mut table = [Class::Unknown; 256];
    let mut i = 0;
    while i < WRITE_FREE.len() { table[WRITE_FREE[i].0 as usize] = Class::Free; i += 1; }
    i = 0;
    while i < SHADER_WORK.len() { table[SHADER_WORK[i].0 as usize] = Class::Shader; i += 1; }
    // CONTEXT_CONTROL is write-free unless it turns shadowing on (`classify`).
    table[op::CONTEXT_CONTROL as usize] = Class::ContextControl;
    table[op::SET_CONTEXT_REG as usize] = Class::Ctx;
    table[op::SET_CONTEXT_REG_INDEX as usize] = Class::Ctx;
    table[op::LOAD_CONTEXT_REG_INDEX as usize] = Class::Load;
    // LOAD_CONTEXT_REG (0x61) loads a context register range from memory: refused, never skipped.
    table[op::LOAD_CONTEXT_REG as usize] = Class::RegLoad;
    table[op::CLEAR_STATE as usize] = Class::Clear;
    table[op::NOP as usize] = Class::Nop;
    table[op::WRITE_DATA as usize] = Class::WriteData;
    table[op::COPY_DATA as usize] = Class::CopyData;
    table[op::DMA_DATA as usize] = Class::DmaData;
    table[op::COND_EXEC as usize] = Class::Cond;
    table[op::INDIRECT_BUFFER as usize] = Class::Indirect;
    table[op::REWIND as usize] = Class::Rewind;
    // The packets that write memory without being a copy: a label or timestamp, an event with an address,
    // a conditional write and an atomic.
    table[op::RELEASE_MEM as usize] = Class::ReleaseMem;
    table[op::EVENT_WRITE as usize] = Class::EventWrite;
    table[op::COND_WRITE as usize] = Class::CondWrite;
    table[ATOMIC_MEM as usize] = Class::AtomicMem;
    table[op::WAIT_REG_MEM as usize] = Class::Wait;
    table[op::WAIT_REG_MEM64 as usize] = Class::Wait;
    table
};

/// A packet that matters here. `aux`: the register range start of a SET, the
/// operation of a private context op, the skipped dwords of a COND_EXEC.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Kind { Set = 1, Load, Clear, Op, RegWrite, Cond, Branch, Indirect, Rewind, Changed, MemWrite, Unknown, Draw, WaitWrite }

impl Kind {
    fn from_u8(kind: u8) -> Option<Self> {
        Some(match kind {
            1 => Self::Set, 2 => Self::Load, 3 => Self::Clear, 4 => Self::Op, 5 => Self::RegWrite,
            6 => Self::Cond, 7 => Self::Branch, 8 => Self::Indirect, 9 => Self::Rewind, 11 => Self::MemWrite,
            12 => Self::Unknown, 14 => Self::WaitWrite,
            _ => return None,
        })
    }
}

const AUX_MASK: u32 = 0x00ff_ffff;

/// The class of one header with the first payload words. Only type-3 packets
/// count. `payload` is as much of the payload as the caller holds (up to 6).
fn classify(header: u32, payload: &[u32]) -> Option<(Kind, u32)> {
    if header >> 30 != 3 { return None; }
    let count = (header >> 16) & 0x3fff;
    if count == 0x3fff { return None; }
    let n = count + 1;
    match CLASS[((header >> 8) & 0xff) as usize] {
        Class::Free => None,
        // PM4 IT_CONTEXT_CONTROL (0x28, as in the open AMD GPU driver headers `sid.h`, `cikd.h`: CC0_* and CC1_*):
        // payload dword 0 is the load control (CC0: bit 0 global config, 1 per-context state, 15 global uconfig,
        // 16 graphics SH, 24 compute SH, 28 CE RAM, 31 update load enables); payload dword 1 is the shadow control
        // (CC1: the same bits 0, 1, 15, 16, 24 for what is shadowed, bit 31 update shadow enables). With any shadow bit
        // set, the command processor also writes each later SET packet's registers to the shadow memory, a
        // guest write no packet names. A packet with no shadow dword cannot be told from one that sets them.
        // Load bits alone (dword 1 zero) write nothing and touch no register: write-free.
        Class::ContextControl => match payload.get(1) {
            Some(0) => None,
            _ => Some((Kind::Unknown, 0)),
        },
        // A draw or dispatch: no effect on the register, but the shaders it starts may store (reach.rs). Never
        // receipted at emit; the raw walk names it so that its address is listed.
        Class::Shader => Some((Kind::Draw, 0)),
        // PM4 WAIT_REG_MEM (0x3c) and WAIT_REG_MEM64 (0x93), first payload dword: bits 2:0 function, bits 5:4
        // memory space, bits 7:6 operation, bit 8 engine. Operation 0 only waits. Operation 1 (write, wait,
        // write a register) writes a register, so any other operation, or a packet with no control word, may
        // have written register 0x204 or memory: refused by name.
        Class::Wait => match payload.first() {
            Some(control) if (control >> 6) & 3 == 0 => None,
            _ => Some((Kind::WaitWrite, 0)),
        },
        Class::Unknown => Some((Kind::Unknown, 0)),
        Class::Ctx => {
            let start = payload.first()? & 0xffff;
            (n >= 2 && start <= u32::from(CLIP_REGISTER) && u32::from(CLIP_REGISTER) < start + n - 1)
                .then_some((Kind::Set, start))
        }
        Class::Load => Some((Kind::Load, 0)),
        Class::RegLoad => Some((Kind::RegWrite, 0)),
        Class::Clear => Some((Kind::Clear, 0)),
        Class::Nop => match payload {
            // An operation too wide for the aux field stays above 3 (`min`), so it is never read as a small one.
            [DS_MAGIC, pop::CONTEXT_STATE, operation, ..] => Some((Kind::Op, (*operation).min(AUX_MASK))),
            [DS_MAGIC, pop::BRANCH, ..] => Some((Kind::Branch, 0)),
            // The title's LOD statistics: the command processor writes the counter buffer.
            [DS_MAGIC, pop::LOD_STATS, ..] => Some((Kind::MemWrite, 0)),
            // A draw on the console (agc_cmd.rs): its shaders may store, so it is listed like any draw.
            [DS_MAGIC, pop::DRAW_INDEX_MULTI_INSTANCED, ..] => Some((Kind::Draw, 0)),
            [DS_MAGIC, operation, ..] if !private_free(*operation) => Some((Kind::Unknown, 0)),
            _ => None,
        },
        // Memory destinations are 1, 2 and 5: the write is kept and checked against what the fold read.
        // Register and unknown ones refuse.
        Class::WriteData | Class::CopyData => match (*payload.first()? >> 8) & 0xf {
            1 | 2 | 5 => Some((Kind::MemWrite, 0)),
            _ => Some((Kind::RegWrite, 0)),
        },
        // RELEASE_MEM, ATOMIC_MEM: memory, whatever the payload; the target (or that none is written) is read
        // from the packet's words when its writes are collected.
        Class::ReleaseMem | Class::AtomicMem => Some((Kind::MemWrite, 0)),
        // An EVENT_WRITE with only its event word carries no address and writes nothing.
        Class::EventWrite => (n != 1).then_some((Kind::MemWrite, 0)),
        // COND_WRITE: bit 8 of the control word is the write space (1 memory, else a register).
        Class::CondWrite => match payload.first() {
            Some(control) if (control >> 8) & 1 == 0 => Some((Kind::RegWrite, 0)),
            _ => Some((Kind::MemWrite, 0)),
        },
        Class::DmaData => match payload {
            [control, _, _, _, _, last, ..] if (control >> 20) & 3 != 1 && (last >> 27) & 1 == 0 => Some((Kind::MemWrite, 0)),
            _ => Some((Kind::RegWrite, 0)),
        },
        Class::Cond => Some((Kind::Cond, payload.get(3).map_or(0x3fff, |word| word & 0x3fff))),
        Class::Indirect => Some((Kind::Indirect, 0)),
        Class::Rewind => Some((Kind::Rewind, 0)),
    }
}

// ---------------------------------------------------------------------------
// Per-CB slots: written by one owner thread, read at submit.

struct Slot {
    cb: AtomicU64,
    generation: AtomicU64,
    owner: AtomicU64,
    start: AtomicU64,
    end: AtomicU64,
    failed: AtomicU32,
    submitted: AtomicU64,
    run_count: AtomicU32,
    // start, end, hash of the words emitted into the run
    runs: [[AtomicU64; 3]; RUNS],
    receipt_count: AtomicU32,
    receipts: [[AtomicU64; 2]; RECEIPTS],
    hook_count: AtomicU32,
    hooks: [[AtomicU64; 6]; HOOKS],
    // The byte offset from `start` of each draw or dispatch packet emitted, and the lowest one that did not fit.
    draw_count: AtomicU32,
    draw_lost: AtomicU64,
    draws: [AtomicU32; DRAWS],
    sw: Mutex<Option<Arc<sw::Generation>>>,
}

impl Slot {
    fn new() -> Self {
        Self {
            cb: AtomicU64::new(0), generation: AtomicU64::new(0), owner: AtomicU64::new(0),
            start: AtomicU64::new(0), end: AtomicU64::new(0), failed: AtomicU32::new(0),
            submitted: AtomicU64::new(0), run_count: AtomicU32::new(0),
            runs: [const { [const { AtomicU64::new(0) }; 3] }; RUNS],
            receipt_count: AtomicU32::new(0),
            receipts: [const { [const { AtomicU64::new(0) }; 2] }; RECEIPTS],
            hook_count: AtomicU32::new(0),
            hooks: [const { [const { AtomicU64::new(0) }; 6] }; HOOKS],
            draw_count: AtomicU32::new(0), draw_lost: AtomicU64::new(0),
            draws: [const { AtomicU32::new(0) }; DRAWS],
            sw: Mutex::new(None),
        }
    }

    fn fail(&self, reason: StampRefusal) {
        let _ = self.failed.compare_exchange(0, reason as u32 + 1, Relaxed, Relaxed);
    }

    #[cfg(test)]
    fn legacy_owned(&self) -> bool {
        let me = thread_id();
        match self.owner.load(Relaxed) {
            owner if owner == me => true,
            0 => self.owner.compare_exchange(0, me, Relaxed, Relaxed).is_ok(),
            _ => false,
        }
    }

    /// Clears the slot for a new construction of `cb`. The generation reads 0
    /// while it changes, so a concurrent reader refuses.
    fn reset(&self, current: &mut Option<Arc<sw::Generation>>, cb: u64, start: u64, end: u64) {
        if let Some(old) = current.take() { old.retire(); }
        self.generation.store(0, Release);
        self.cb.store(cb, Relaxed);
        self.owner.store(0, Relaxed);
        self.failed.store(0, Relaxed);
        self.submitted.store(0, Relaxed);
        self.run_count.store(0, Relaxed);
        self.receipt_count.store(0, Relaxed);
        self.hook_count.store(0, Relaxed);
        self.draw_count.store(0, Relaxed);
        self.draw_lost.store(0, Relaxed);
        self.start.store(start, Relaxed);
        self.end.store(end, Relaxed);
    }
}

struct Table {
    slots: Box<[Slot]>,
    by_base: Box<[[AtomicU64; 2]]>,
}

impl Table {
    fn new() -> Self {
        Self {
            slots: (0..SLOTS).map(|_| Slot::new()).collect(),
            by_base: (0..BY_BASE).map(|_| [const { AtomicU64::new(0) }; 2]).collect(),
        }
    }

    fn clear(&self) {
        sw::clear_index();
        for slot in self.slots.iter() {
            if let Some(old) = slot.sw.lock().take() { old.retire(); }
            slot.generation.store(0, Relaxed);
            slot.cb.store(0, Relaxed);
        }
        for entry in self.by_base.iter() {
            entry[0].store(0, Relaxed);
            entry[1].store(0, Relaxed);
        }
    }

    fn home(key: u64, size: usize) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & (size - 1)
    }

    fn probe(&self, cb: u64) -> Option<usize> {
        let home = Self::home(cb, SLOTS);
        (0..PROBES).map(|step| (home + step) & (SLOTS - 1)).find(|&i| self.slots[i].cb.load(Acquire) == cb)
    }

    /// The slot of `cb`, or a free one. Err when the probe run is full.
    fn claim(&self, cb: u64) -> Result<usize, ()> {
        let home = Self::home(cb, SLOTS);
        for step in 0..PROBES {
            let i = (home + step) & (SLOTS - 1);
            let key = &self.slots[i].cb;
            match key.load(Acquire) {
                found if found == cb => return Ok(i),
                0 => if key.compare_exchange(0, cb, Acquire, Relaxed).is_ok() { return Ok(i); },
                _ => {}
            }
        }
        Err(())
    }

    fn index_base(&self, base: u64, slot: usize) -> Result<(), ()> {
        let epoch = EPOCH.load(Acquire);
        if !ue::active(epoch) { return Err(()); }
        let home = Self::home(base >> 2, BY_BASE);
        for step in 0..PROBES {
            let entry = &self.by_base[(home + step) & (BY_BASE - 1)];
            let key = entry[0].load(Acquire);
            if key == base || (key == 0 && entry[0].compare_exchange(0, base, AcqRel, Relaxed).is_ok()) {
                let old = entry[1].load(Acquire);
                let previous = old & !ue::COLLISION;
                let next = slot as u64 + 1;
                let mut collision = old & ue::COLLISION;
                if previous != 0 && previous != next {
                    let other = &self.slots[previous as usize - 1];
                    if other.start.load(Relaxed) == base && other.cb.load(Relaxed) != 0 {
                        if !ue::active(epoch) { return Err(()); }
                        collision = ue::COLLISION;
                        other.fail(StampRefusal::UnmappedEntry);
                        self.slots[slot].fail(StampRefusal::UnmappedEntry);
                    }
                }
                if !ue::active(epoch) { return Err(()); }
                // One publication attempt. A raced replacement leaves the base ambiguous.
                if entry[1].compare_exchange(old, next | collision, AcqRel, Acquire).is_err() {
                    if ue::active(epoch) { entry[1].fetch_or(ue::COLLISION, Release); }
                    return Err(());
                }
                return Ok(());
            }
        }
        Err(())
    }

    fn by_base(&self, base: u64) -> Result<&Slot, UnmappedEntry> {
        if !ue::active(EPOCH.load(Acquire)) { return Err(UnmappedEntry::NoLiveSlot); }
        let home = Self::home(base >> 2, BY_BASE);
        for step in 0..PROBES {
            let entry = &self.by_base[(home + step) & (BY_BASE - 1)];
            match entry[0].load(Acquire) {
                key if key == base => {
                    let indexed = entry[1].load(Acquire);
                    let index = indexed & !ue::COLLISION;
                    let slot = &self.slots[index.checked_sub(1).ok_or(UnmappedEntry::NoLiveSlot)? as usize];
                    if slot.start.load(Relaxed) != base { return Err(UnmappedEntry::NoLiveSlot); }
                    if slot.generation.load(Acquire) == 0 { return Err(UnmappedEntry::ZeroGeneration); }
                    if indexed & ue::COLLISION != 0 && matches!(StampRefusal::from_code(slot.failed.load(Relaxed)),
                        None | Some(StampRefusal::UnmappedEntry))
                    {
                        return Err(UnmappedEntry::DuplicateBase);
                    }
                    return Ok(slot);
                }
                0 => return Err(UnmappedEntry::NoLiveSlot),
                _ => {}
            }
        }
        Err(UnmappedEntry::NoLiveSlot)
    }
}

static EPOCH: AtomicU64 = AtomicU64::new(0);
static READY: AtomicBool = AtomicBool::new(false);
static AUDIT: AtomicBool = AtomicBool::new(false);
static DIAG: AtomicBool = AtomicBool::new(false);
static LOST: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(0);
static THREADS: AtomicU64 = AtomicU64::new(0);
static TABLE: OnceLock<Table> = OnceLock::new();
static FOLD: Mutex<Fold> = Mutex::new(Fold::new());
/// The fold's `unlisted` as it is now. A stream keeps the list as it was when the stream was made, so a submission
/// applied after it (a compute submission a label wait orders before one of the stream's draws) is only here. Every
/// lookup reads this list, not just the stream's, and refuses while one of its submissions is not proven complete.
static LIVE_UNLISTED: RwLock<Option<Arc<[(u32, u64)]>>> = RwLock::new(None);
static REPORT_EPOCH: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD: Cell<u64> = const { Cell::new(0) };
    static CACHE: Cell<(u64, usize, u64)> = const { Cell::new((0, 0, 0)) };
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

#[derive(Default)]
struct Scratch {
    words: Vec<u32>,
    pairs: Vec<(u16, u32)>,
}

fn thread_id() -> u64 {
    THREAD.with(|id| {
        if id.get() == 0 { id.set(THREADS.fetch_add(1, Relaxed) + 1); }
        id.get()
    })
}

// ---------------------------------------------------------------------------
// Counters

const STAMPED: usize = 0;
const RECEIPT_FORMS: usize = 1;
const MATCHED: usize = 2;
const HLE_RUNS: usize = 3;
const GAP_WORDS: usize = 4;
const GAP_PACKETS: usize = 5;
const ENTRIES: usize = 6;
const ENTRIES_REFUSED: usize = 7;
const APPLIED: usize = 8;
const HOOKS_SEEN: usize = 9;
const CONSTRUCTS: usize = 10;
const PREPARE_TICKS: usize = 11;
const APPLY_TICKS: usize = 12;
const RECHECK_TICKS: usize = 13;
const LOCK_TICKS: usize = 14;
const TABLE_FULL: usize = 15;
const AUDIT_ENTRIES: usize = 16;
const AUDIT_MISMATCH: usize = 17;
const AUDIT_TICKS: usize = 18;
const VERIFY_TICKS: usize = 19;
const VERIFY_WORDS: usize = 20;
const RUNS_REWRITTEN: usize = 21;
const MEM_WRITES: usize = 22;
const BLIND_ENTRIES: usize = 23;
const BLIND_UNKNOWN: usize = 24;
const GFX_SHADOW_TICKS: usize = 25;
const COMPUTE_ENTRIES: usize = 26;
const GOVERNING_WORDS: usize = 27;
const CHAIN_FOLLOWED: usize = 28;
const CHAIN_WORDS: usize = 29;
const CHAIN_TICKS: usize = 30;
const DRAW_CHECKS: usize = 31;
const DRAW_WORDS: usize = 32;
const DRAW_BLOCKS: usize = 33;
const DRAW_TICKS: usize = 34;
const DRAW_LOOKUPS: usize = 35;
const REACH_LOOKUPS: usize = 36;
const REACH_TICKS: usize = 37;
const COMPUTE_BLIND_TICKS: usize = 38;
const REACH_UNLISTED_QUEUE: usize = 39;
const REACH_HOP_CAP: usize = 40;
const WALK_REACH_LOOKUPS: usize = 41;
const SHADER_WRITE_CHECK_LOOKUPS: usize = 42;
const COUNTERS: usize = 43;

#[derive(Clone, Copy)]
enum UnmappedEntry { EmptySpan, SpanOverflow, NoLiveSlot, ZeroGeneration, DuplicateBase }

const UNMAPPED_NAMES: [&str; 5] = [
    "empty_span", "span_overflow", "no_live_slot", "zero_generation", "duplicate_base",
];
const WRITER_PRODUCERS: [&str; 2] = ["emit", "title_clip_hook"];
const WRITER_ROLES: [&str; 5] = ["submit", "cp", "parallel_worker", "title", "other"];
const WRITER_OPCODES: [&str; 8] = [
    "draw_index_indirect", "draw", "dispatch", "set_context_reg", "load_context_reg",
    "clear_state", "other", "none",
];
const LOOKUP_BUCKETS: [&str; 6] = [
    "family_1_first", "family_1_later", "other_proven_first", "other_proven_later",
    "unknown_first", "unknown_later",
];

static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
// Reset and charge under FOLD so an admitted compute apply cannot charge the next arm.
static COMPUTE_APPLY_TICKS: AtomicU64 = AtomicU64::new(0);
static UNSTAMPED: [AtomicU64; StampRefusal::ALL.len()] = [const { AtomicU64::new(0) }; StampRefusal::ALL.len()];
static UNMAPPED: [AtomicU64; UNMAPPED_NAMES.len()] = [const { AtomicU64::new(0) }; UNMAPPED_NAMES.len()];
static SHARED_WRITER: [[[AtomicU64; WRITER_OPCODES.len()]; WRITER_ROLES.len()]; WRITER_PRODUCERS.len()] =
    [const { [const { [const { AtomicU64::new(0) }; WRITER_OPCODES.len()] }; WRITER_ROLES.len()] }; WRITER_PRODUCERS.len()];
static LOOKUP_REFUSALS: [[AtomicU64; LOOKUP_BUCKETS.len()]; StampRefusal::ALL.len()] =
    [const { [const { AtomicU64::new(0) }; LOOKUP_BUCKETS.len()] }; StampRefusal::ALL.len()];

fn bump(counter: usize, by: u64) {
    COUNT[counter].fetch_add(by, Relaxed);
}

fn count_draw(epoch: u64, result: Result<u8, StampRefusal>, gates: sw::GatePasses,
    member: impl FnOnce() -> (bool, Option<u8>), first_wall: impl FnOnce() -> bool,
) {
    if !sw::live(epoch) { return; }
    sw::work(sw::Work::Counter, 1);
    match result {
        Ok(_) => bump(STAMPED, 1),
        Err(reason) => {
            UNSTAMPED[reason as usize].fetch_add(1, Relaxed);
            let (first, proven_family) = member();
            if proven_family == Some(1) { sw::count_next_wall(epoch, gates, reason, first_wall); }
            let family = match proven_family { Some(1) => 0, Some(_) => 1, None => 2 };
            LOOKUP_REFUSALS[reason as usize][family * 2 + usize::from(!first)].fetch_add(1, Relaxed);
        }
    }
}

#[cold]
fn note_shared_writer(header: Option<u32>) {
    let role = if crate::thread::current().is_some() {
        3
    } else {
        let name = crate::log::thread_name();
        if name.starts_with("gpu-submit") {
            0
        } else if name.starts_with("gpu-rec")
            || name.starts_with("gpu-gfx-par")
            || (name.starts_with("gpu-acb") && name.contains("-par"))
        {
            2
        } else if name == "gpu-gfx" || name.starts_with("gpu-acb") || name == "gpu-replay" {
            1
        } else {
            4
        }
    };
    let opcode = match header {
        Some(header) if header >> 30 == 3 => match (header >> 8) & 0xff {
            op::DRAW_INDEX_INDIRECT => 0,
            op::DRAW_INDIRECT | op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2
            | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_MULTI_AUTO => 1,
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => 2,
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => 3,
            op::LOAD_CONTEXT_REG | op::LOAD_CONTEXT_REG_INDEX => 4,
            op::CLEAR_STATE => 5,
            _ => 6,
        },
        Some(_) => 6,
        None => 7,
    };
    SHARED_WRITER[usize::from(header.is_none())][role][opcode].fetch_add(1, Relaxed);
}

// ---------------------------------------------------------------------------
// Arming

/// The title's helper at +1d182f0..+1d18456 (the pair append and count update) is the one the hooks read.
pub(in crate::gpu::native_pass) fn image_matches(image: &[u8]) -> bool {
    image.get(0x1d182f0..0x1d18456).map(crate::titlefix::fnv1a) == Some(0xa68698ac58338a27)
}

pub(crate) fn epoch() -> u64 {
    #[cfg(test)]
    EPOCH_LOADS.fetch_add(1, Relaxed);
    EPOCH.load(Relaxed)
}

/// The armed epoch for the job-group hooks' gate and handlers (`readers::submit_sites`): the same word, and not one of
/// the loads the title's patch writers count.
pub(in crate::gpu::native_pass) fn armed_epoch() -> u64 {
    EPOCH.load(Relaxed)
}

/// A graphics submit call returned an error to the title (`agcdriver.rs`, on that error path only): counted when the
/// call ran inside a job's group.
pub(crate) fn submit_failed() {
    if EPOCH.load(Relaxed) != 0 { ue::serial::submit_failed(); }
}

/// Tests count the loads `epoch` makes for the title's patch writers (the off path must make none).
#[cfg(test)]
pub(crate) static EPOCH_LOADS: AtomicU64 = AtomicU64::new(0);

pub(in crate::gpu::native_pass) fn arm(epoch: u64, ready: bool) {
    EPOCH.store(0, Release);
    super::super::span::set_stamp_bit(false);
    if epoch == 0 { return; }
    let table = TABLE.get_or_init(Table::new);
    table.clear();
    sw::reset_counts();
    split::reset();
    // The clock the split timers convert with, measured now: never on a hot path.
    let _ = crate::gpu::threadcpu::tsc_hz();
    pw::reset_before_arm();
    for counter in COUNT.iter().chain(&UNSTAMPED).chain(&UNMAPPED)
        .chain(SHARED_WRITER.iter().flatten().flatten()).chain(LOOKUP_REFUSALS.iter().flatten())
    {
        counter.store(0, Relaxed);
    }
    // Every apply takes this lock after it saw the epoch, so none runs between the new epoch and the seeds below.
    let mut fold = FOLD.lock();
    *fold = Fold::new();
    ue::serial::reset();
    COMPUTE_APPLY_TICKS.store(0, Relaxed);
    *LIVE_UNLISTED.write() = None;
    LOST.store(false, Relaxed);
    AUDIT.store(false, Relaxed);
    DIAG.store(false, Relaxed);
    READY.store(ready, Relaxed);
    REPORT_EPOCH.store(epoch, Relaxed);
    super::super::span::set_stamp_bit(true);
    EPOCH.store(epoch, Release);
    // Work submitted before this arm was never listed (its submissions were not applied, or were prepared with the
    // stamp off): each queue's submitted count at this point is a submission that may still be running, so it is
    // unlisted until the source proves it complete. Read after the epoch is stored: a submission numbered later
    // is applied, and listed there (`admit`). Cost: one read of each queue per arm.
    let queues = queue_counts();
    for &(queue, submitted) in &queues {
        if submitted != 0 { fold.note_unlisted(queue, submitted); }
    }
    pw::publish_epoch(epoch, || queues);
    ue::publish_epoch(epoch);
}

/// Each queue's newest submission sequence at this moment.
#[cfg(not(test))]
fn queue_counts() -> Vec<(u32, u64)> { crate::gpu::submitted_counts() }

#[cfg(test)]
fn queue_counts() -> Vec<(u32, u64)> { TEST_SEEDS.lock().clone() }

/// `clip_stamp_audit`: every entry is also walked header by header (option A), counted against
/// the receipt-and-gap result (C) and timed. Off unless asked for.
pub(in crate::gpu::native_pass) fn arm_audit(on: bool) {
    AUDIT.store(on, Relaxed);
}

/// `clip_stamp_diag` (needs `clip_stamp`): retain the existing unscored row for report readers.
pub(in crate::gpu::native_pass) fn arm_diag(on: bool) {
    DIAG.store(on, Relaxed);
}

/// A fiber switched in or out on this thread: the thread's chain of submit calls ends (`ue::serial::switch`).
/// Called only where the native pass lifetimes are active.
pub(crate) fn fiber_switch() {
    ue::serial::switch();
}

pub(in crate::gpu) fn stop() {
    super::super::span::set_stamp_bit(false);
    EPOCH.store(0, Release);
}

/// What `arm` takes as each queue's submitted count (tests; production reads the queues).
#[cfg(test)]
static TEST_SEEDS: Mutex<Vec<(u32, u64)>> = Mutex::new(Vec::new());

#[cfg(test)]
fn set_test_seeds(seeds: &[(u32, u64)]) { *TEST_SEEDS.lock() = seeds.to_vec(); }

#[cfg(test)]
fn slots_in_use() -> usize {
    TABLE.get().map_or(0, |table| table.slots.iter().filter(|slot| slot.cb.load(Relaxed) != 0).count())
}

#[cfg(test)]
fn receipts_in_use() -> u64 {
    TABLE.get().map_or(0, |table| table.slots.iter().filter(|slot| slot.cb.load(Relaxed) != 0).map(|slot| {
        u64::from(slot.receipt_count.load(Relaxed)) + u64::from(slot.hook_count.load(Relaxed)) + u64::from(slot.run_count.load(Relaxed))
    }).sum())
}

// ---------------------------------------------------------------------------
// Producer side: construct, grow, emit, hook. No locks.

pub(crate) fn construct(epoch: u64, cb: u64, begin: u64, end: u64) {
    if !sw::live(epoch) { return; }
    let start = split::tsc();
    construct_live(epoch, cb, begin, end);
    split::timed(split::Kind::Construct, start);
}

fn construct_live(epoch: u64, cb: u64, begin: u64, end: u64) {
    let Some(table) = TABLE.get() else { return; };
    bump(CONSTRUCTS, 1);
    let valid = cb != 0 && begin != 0 && begin & 3 == 0 && end > begin && end - begin <= 1 << 30;
    if cb == 0 || (!valid && table.probe(cb).is_none()) { return; }
    let Ok(index) = table.claim(cb) else {
        bump(TABLE_FULL, 1);
        return;
    };
    let slot = &table.slots[index];
    let Some(mut current) = slot.sw.try_lock() else {
        sw::unknown_writes(epoch);
        return;
    };
    if !sw::live(epoch) { return; }
    if !valid {
        slot.reset(&mut current, 0, 0, 0);
        return;
    }
    slot.reset(&mut current, cb, begin, end);
    if table.index_base(begin, index).is_err() { slot.fail(StampRefusal::TableFull); }
    let id = GENERATION.fetch_add(1, Relaxed) + 1;
    *current = Some(Arc::new(sw::Generation::new(sw::Construction { epoch, cb, id, begin, end })));
    if let Some(held) = current.as_ref() { sw::index_generation(index, held); }
    sw::publish_lifecycle(epoch, cb, id, begin..end);
    slot.generation.store(id, Release);
}

/// The command buffer changed its storage (grow callback): its words moved.
pub(crate) fn invalidate(epoch: u64, cb: u64) {
    if !sw::live(epoch) { return; }
    let Some(table) = TABLE.get() else { return; };
    if let Some(index) = table.probe(cb) {
        let slot = &table.slots[index];
        if let Ok(record) = sw::record(slot, epoch) { record.retire(); }
        slot.fail(StampRefusal::Grown);
        sw::publish_lifecycle(epoch, cb, 0, 0..0);
    }
}

fn find(table: &'static Table, cb: u64) -> Option<&'static Slot> {
    let (key, index, generation) = CACHE.get();
    if key == cb {
        let slot = &table.slots[index];
        if slot.generation.load(Relaxed) == generation { return Some(slot); }
    }
    let index = table.probe(cb)?;
    let slot = &table.slots[index];
    let generation = slot.generation.load(Acquire);
    if generation == 0 { return None; }
    CACHE.set((cb, index, generation));
    Some(slot)
}

fn push_receipt(slot: &Slot, packet: u64, header: u32, kind: Kind, aux: u32) {
    let at = slot.receipt_count.load(Relaxed) as usize;
    if at == RECEIPTS {
        slot.fail(StampRefusal::ReceiptOverflow);
        return;
    }
    slot.receipts[at][0].store(packet, Relaxed);
    slot.receipts[at][1].store(u64::from(header) | (kind as u64) << 32 | u64::from(aux & AUX_MASK) << 40, Relaxed);
    slot.receipt_count.store(at as u32 + 1, Release);
}

/// One word of a run hash: the word xor the key of its address, multiplied and folded.
/// A different word at the same address always gives a different term.
fn word_term(address: u64, word: u32) -> u64 {
    let x = (u64::from(word) ^ address.wrapping_mul(KEY_STEP)).wrapping_mul(MIX);
    x ^ (x >> 32)
}

/// The hash of `words` stored from `address`: the wrapping sum of their terms. Order does not matter
/// inside the sum, so a run's hash extends one emit at a time and verifies in any chunking.
fn words_hash(address: u64, words: &[u32]) -> u64 {
    let mut key = address.wrapping_mul(KEY_STEP);
    let step = KEY_STEP.wrapping_mul(4);
    let mut sum = 0u64;
    for &word in words {
        let x = (u64::from(word) ^ key).wrapping_mul(MIX);
        sum = sum.wrapping_add(x ^ (x >> 32));
        key = key.wrapping_add(step);
    }
    sum
}

/// Pins the construction before the title can reserve or copy command words.
pub(crate) fn begin_emit(epoch: u64, cb: u64) -> Option<sw::Emit> {
    if !sw::live(epoch) { return None; }
    if !split::tick(split::Kind::Emit) {
        split::set_part(None);
        return begin_emit_live(epoch, cb);
    }
    let start = split::tsc();
    let pin = begin_emit_live(epoch, cb);
    split::set_part(Some(split::tsc().wrapping_sub(start)));
    pin
}

fn begin_emit_live(epoch: u64, cb: u64) -> Option<sw::Emit> {
    if sw::legacy() { return None; }
    let slot = find(TABLE.get()?, cb)?;
    sw::Emit::begin(slot, epoch, cb)
}

/// The title patched the 0x9F header at `cmd` in place: `field` and the resulting words (never the amount added).
/// The patch writers (agc_cmd.rs `patch_reg_addr`, `patch_reg_count`) carry no command buffer, so the header must
/// lie in exactly one live generation (`sw::patch_header`). Nothing is read or written when the stamp is off.
#[allow(dead_code)] // agc_cmd.rs calls it from its two patch writers (lane C2-W / the emit owner).
pub(crate) fn patch_header(epoch: u64, cmd: u64, field: sw::PatchField, words: [u32; 2]) {
    if !sw::live(epoch) { return; }
    if !split::tick(split::Kind::Patch) {
        sw::patch_header(epoch, cmd, field, words);
        return;
    }
    let start = split::tsc();
    sw::patch_header(epoch, cmd, field, words);
    split::sample(split::Kind::Patch, split::tsc().wrapping_sub(start));
}

pub(crate) fn finish_emit(pin: Option<sw::Emit>, epoch: u64, cb: u64, p: u64, dw: &[u32]) {
    if !sw::live(epoch) || dw.is_empty() { return; }
    let Some(part) = split::take_part() else {
        finish_emit_live(pin, epoch, cb, p, dw);
        return;
    };
    let start = split::tsc();
    finish_emit_live(pin, epoch, cb, p, dw);
    split::sample(split::Kind::Emit, part.wrapping_add(split::tsc().wrapping_sub(start)));
}

fn finish_emit_live(pin: Option<sw::Emit>, epoch: u64, cb: u64, p: u64, dw: &[u32]) {
    #[cfg(test)]
    if sw::legacy() { legacy_emit(epoch, cb, p, dw); }
    #[cfg(not(test))]
    let _ = cb;
    if let Some(pin) = pin { pin.publish(p, dw); }
}

#[cfg(test)]
fn emit(epoch: u64, cb: u64, p: u64, dw: &[u32]) {
    finish_emit(begin_emit(epoch, cb), epoch, cb, p, dw);
}

#[cfg(test)]
fn legacy_emit(epoch: u64, cb: u64, p: u64, dw: &[u32]) {
    if !sw::live(epoch) || dw.is_empty() { return; }
    let Some(table) = TABLE.get() else { return; };
    let Some(slot) = find(table, cb) else { return; };
    if slot.failed.load(Relaxed) != 0 { return; }
    if !slot.legacy_owned() {
        slot.fail(StampRefusal::SharedWriter);
        note_shared_writer(Some(dw[0]));
        return;
    }
    let header = dw[0];
    let class = if header >> 30 == 3 { CLASS[((header >> 8) & 0xff) as usize] } else { Class::Free };
    let mut hash = words_hash(p, dw);
    if class == Class::Load && dw.len() >= 4 && (header >> 16) & 0x3fff != 0x3fff {
        // The title's helper updates the count word of its own 0x9F block in place after this emit.
        // The block is read again at prepare (header, table, pairs), so that word is not part of the hash.
        hash = hash.wrapping_sub(word_term(p + 12, dw[3]));
    }
    let end = p + dw.len() as u64 * 4;
    let runs = slot.run_count.load(Relaxed) as usize;
    if runs != 0 && slot.runs[runs - 1][1].load(Relaxed) == p {
        let run = &slot.runs[runs - 1];
        run[2].store(run[2].load(Relaxed).wrapping_add(hash), Relaxed);
        run[1].store(end, Release);
    } else if runs < RUNS {
        slot.runs[runs][0].store(p, Relaxed);
        slot.runs[runs][1].store(end, Relaxed);
        slot.runs[runs][2].store(hash, Relaxed);
        slot.run_count.store(runs as u32 + 1, Release);
    } else {
        slot.fail(StampRefusal::RunOverflow);
        return;
    }
    let private_draw = class == Class::Nop && matches!(dw, [_, DS_MAGIC, pop::DRAW_INDEX_MULTI_INSTANCED, ..]);
    if class == Class::Shader || private_draw {
        // The packet's address is kept: the shaders it starts may store (reach.rs).
        let offset = p.wrapping_sub(slot.start.load(Relaxed));
        let at = slot.draw_count.load(Relaxed) as usize;
        if offset >= 1 << 30 || at == DRAWS {
            // The lowest draw that was not kept (offset + 1; 0 none): from there on the buffer's draws are not listed.
            let mark = if offset >= 1 << 30 { 1 } else { offset + 1 };
            let kept = slot.draw_lost.load(Relaxed);
            if kept == 0 || mark < kept { slot.draw_lost.store(mark, Relaxed); }
        } else {
            slot.draws[at].store(offset as u32, Relaxed);
            slot.draw_count.store(at as u32 + 1, Release);
        }
        return;
    }
    if class == Class::Free { return; }
    if let Some((kind, aux)) = classify(header, &dw[1..dw.len().min(7)]) {
        push_receipt(slot, p, header, kind, aux);
    }
}

fn checked<const N: usize>(at: u64, map_gen: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    copy_checked_walk(at, &mut bytes, map_gen).ok()?;
    Some(bytes)
}

fn qword(bytes: &[u8], at: usize) -> u64 { u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) }
fn dword(bytes: &[u8], at: usize) -> u32 { u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) }

/// A title hook after it stored the cached 0x204 word at `[encoder+0xfc]` and
/// after it appended that pair to the open block: each hook site is the return
/// address of the pair-append helper call, which has stored the pair, the remaining
/// count and the packet count by then. The receipt names the block, the pair index
/// and the word.
pub(in crate::gpu::native_pass) fn hook(epoch: u64, site: u64, encoder: u64) {
    if !sw::live(epoch) { return; }
    let start = split::tsc();
    hook_live(epoch, site, encoder);
    split::timed(split::Kind::ClipHook, start);
}

/// The hook dispatcher's Submit subscriber loop, timed (split S4); the stamp off runs it bare.
pub(in crate::gpu::native_pass) fn submit_scope(run: impl FnOnce()) {
    if EPOCH.load(Relaxed) == 0 {
        run();
        return;
    }
    let start = split::tsc();
    run();
    split::timed(split::Kind::SubmitHook, start);
}

fn hook_live(epoch: u64, _site: u64, encoder: u64) {
    let Some(table) = TABLE.get() else { return; };
    bump(HOOKS_SEEN, 1);
    sw::work(sw::Work::Copy, 8);
    let map_gen = MAP_GEN.load(Acquire);
    let Some(cb) = checked::<8>(encoder, map_gen).map(u64::from_le_bytes) else {
        // Without the command buffer there is no slot to refuse: the window is lost.
        LOST.store(true, Relaxed);
        return;
    };
    let Some(slot) = find(table, cb) else { return; };
    if slot.failed.load(Relaxed) != 0 { return; }
    #[cfg(test)]
    if sw::legacy() && !slot.legacy_owned() {
        slot.fail(StampRefusal::SharedWriter);
        note_shared_writer(None);
        return;
    }
    let pin = if sw::legacy() { None } else {
        let Some(pin) = sw::Emit::begin(slot, epoch, cb) else { return; };
        if checked::<8>(encoder, map_gen).map(u64::from_le_bytes) != Some(cb) {
            pin.fail(StampRefusal::HookCapture);
            return;
        }
        Some(pin)
    };
    let capture = (|| {
        sw::work(sw::Work::Copy, 4 + 8 + 32 + 0x38 + 8);
        let word = checked::<4>(encoder.checked_add(0xfc)?, map_gen).map(u32::from_le_bytes)?;
        let data_cb = checked::<8>(cb.checked_add(0x200)?, map_gen).map(u64::from_le_bytes)?;
        let data = checked::<32>(data_cb, map_gen)?;
        let (data_begin, data_end, data_cursor) = (qword(&data, 0), qword(&data, 8), qword(&data, 24));
        let state = checked::<0x38>(cb.checked_add(0x218)?, map_gen)?;
        let (block, pairs) = (qword(&state, 0), qword(&state, 8));
        // The helper keeps the remaining count at +44h and the capacity at +54h of its frame.
        let (remaining, capacity) = (dword(&state, 0x24), dword(&state, 0x34));
        let pair = capacity.checked_sub(remaining)?.checked_sub(1)?;
        let cursor = checked::<8>(cb.checked_add(16)?, map_gen).map(u64::from_le_bytes)?;
        let (start, stop) = (slot.start.load(Relaxed), slot.end.load(Relaxed));
        (block & 3 == 0 && pairs & 3 == 0 && (start..stop).contains(&block) && pairs >= data_begin
            && pairs >= data_cursor && pairs.checked_add(u64::from(capacity) * 8)? <= data_end
            && block.checked_add(16)? <= cursor && cursor <= stop).then_some(())?;
        Some([block, pairs, u64::from(pair) | u64::from(word) << 32, data_cb, data_begin, data_end])
    })();
    let Some(receipt) = capture else {
        if let Some(pin) = pin { pin.fail(StampRefusal::HookCapture); }
        else { slot.fail(StampRefusal::HookCapture); }
        return;
    };
    if let Some(pin) = pin {
        sw::await_hook_completion(pin, _site, encoder, receipt, map_gen);
        return;
    }
    let at = slot.hook_count.load(Relaxed) as usize;
    if at == HOOKS {
        slot.fail(StampRefusal::ReceiptOverflow);
        return;
    }
    for (cell, value) in slot.hooks[at].iter().zip(receipt) { cell.store(value, Relaxed); }
    slot.hook_count.store(at as u32 + 1, Release);
}

// ---------------------------------------------------------------------------
// Effects and the carried state

/// Where a clip word came from, so that the word can be read again at first use: the SET packet's own
/// value word, or the 0x9F block (header and every pair) it was read from. A value that travels through a
/// context push and pop keeps its origin.
#[derive(Clone)]
enum Origin {
    Packet(u64),
    Block(Arc<PairBlock>),
}

#[derive(Clone)]
enum Val {
    /// The word, where it came from and the ordinal of the graphics entry that wrote it (in `fold` order).
    Word(u32, Origin, u64),
    Default,
    Unknown(StampRefusal),
}

/// What one packet does to the clip register. `Unknown` makes only the value
/// unknown; `Lost` also makes the context stack unknown.
#[derive(Clone)]
enum Effect {
    Set(u32, Origin),
    Clear,
    Push,
    Pop,
    PushClear,
    Unknown(StampRefusal),
    Lost(StampRefusal),
}

/// The memory the entries write (accepted, refused and compute ones), as disjoint ranges in address order. Memory that was
/// written is not a table or a buffer a later read can be proven against: the write may not have run
/// when the later entry was read. Kept for the arm's lifetime, bounded; past the bound nothing is provable.
struct Writes {
    ranges: Vec<(u64, u64)>,
    full: bool,
}

impl Writes {
    const fn new() -> Self { Self { ranges: Vec::new(), full: false } }

    fn hits(&self, read: &Range<u64>) -> bool {
        if self.full { return true; }
        let after = self.ranges.partition_point(|&(start, _)| start < read.end);
        after != 0 && self.ranges[after - 1].1 > read.start
    }

    fn add(&mut self, write: &Range<u64>) {
        if write.start >= write.end { return; }
        let low = self.ranges.partition_point(|&(_, stop)| stop < write.start);
        let high = self.ranges.partition_point(|&(start, _)| start <= write.end);
        if low < high {
            let merged = (write.start.min(self.ranges[low].0), write.end.max(self.ranges[high - 1].1));
            self.ranges.splice(low..high, [merged]);
        } else if self.ranges.len() >= WRITE_RANGES {
            self.full = true;
        } else {
            self.ranges.insert(low, (write.start, write.end));
        }
    }
}

// ---------------------------------------------------------------------------
// Coverage: every word of an entry, hashed per chunk, and what each draw reads again.

/// The wrapping sums of the word terms of one region (an entry, or the target of an indirect buffer) per
/// `CHUNK_BYTES`-aligned chunk. A chunk's sum covers only the words of the region inside it.
struct Sums {
    first: u64,
    sums: Vec<u64>,
}

impl Sums {
    fn new(base: u64, end: u64) -> Self {
        let first = base >> CHUNK_SHIFT;
        let last = (end.max(base + 4) - 1) >> CHUNK_SHIFT;
        Self { first, sums: vec![0; (last - first + 1) as usize] }
    }

    /// Adds the words stored from `address`. Returns their total (what `words_hash` gives).
    fn add(&mut self, address: u64, words: &[u32]) -> u64 {
        let (mut total, mut at, mut rest) = (0u64, address, words);
        while !rest.is_empty() {
            let room = ((CHUNK_BYTES - (at & (CHUNK_BYTES - 1))) / 4) as usize;
            let n = rest.len().min(room);
            let sum = words_hash(at, &rest[..n]);
            if let Some(slot) = self.sums.get_mut(((at >> CHUNK_SHIFT) - self.first) as usize) { *slot = slot.wrapping_add(sum); }
            total = total.wrapping_add(sum);
            at += n as u64 * 4;
            rest = &rest[n..];
        }
        total
    }

    /// `add`, leaving out the words inside `skip` (sorted, disjoint, word aligned): they were added already.
    fn add_outside(&mut self, address: u64, words: &[u32], skip: &[(u64, u64)]) {
        let end = address + words.len() as u64 * 4;
        let slice = |from: u64, to: u64| &words[((from - address) / 4) as usize..((to - address) / 4) as usize];
        let mut at = address;
        for &(start, stop) in skip {
            if stop <= at || start >= end { continue; }
            if start > at { self.add(at, slice(at, start)); }
            at = at.max(stop);
            if at >= end { return; }
        }
        if at < end { self.add(at, slice(at, end)); }
    }
}

/// What a draw's recheck read (for the row).
#[derive(Default)]
struct Reads {
    words: u64,
    blocks: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reread {
    /// The frontier of the region moves on: the lookup is the command processor's own, in stream order.
    Advance,
    /// Every word, from the start, and no frontier moves (a use that credits).
    Fresh,
    /// A lookup off the main command processor: it may run ahead of the words in front of it, so from the given
    /// address on nothing is taken from the frontier. Before it the frontier stands, and does not move.
    From(u64),
}

enum Fail {
    Stream,
    Block,
}

impl From<Fail> for StampRefusal {
    fn from(fail: Fail) -> Self {
        match fail {
            Fail::Stream => Self::StreamChanged,
            Fail::Block => Self::PairChangedAtUse,
        }
    }
}

/// The 0x9F blocks and the indirect buffers read inside a region.
#[derive(Default)]
struct Parts {
    blocks: Vec<Arc<PairBlock>>,
    /// The draw and dispatch packets of the region (sorted when the region is made), and whether some could not be listed.
    draws: Vec<u64>,
    /// The lowest address from which the region's draws are not listed (an unreadable buffer ran there, or more
    /// draws were emitted than were kept).
    draws_lost: Option<u64>,
    /// The indirect buffer (or branch target) reached from the packet at the address, as a region of its own.
    children: Vec<(u64, Arc<Region>)>,
}

/// The words of one region as the fold read them, and how far the command processor's consumption has
/// been checked against them. Chunks, then blocks, then children are reread in stream order up to a draw:
/// a write that the console orders before the draw shows as a different sum, table or child. Nothing is
/// read twice: the frontier is shared by every walk of the entry.
pub(in crate::gpu) struct Region {
    base: u64,
    end: u64,
    first: u64,
    sums: Box<[u64]>,
    blocks: Box<[Arc<PairBlock>]>,
    children: Box<[(u64, Arc<Region>)]>,
    /// The draw and dispatch packets of the region, in address order, and whether more ran that are not listed.
    draws: Box<[u64]>,
    draws_lost: Option<u64>,
    /// The region, or an indirect buffer it ran, holds a draw or has draws that are not listed.
    any_draws: bool,
    chunks_done: AtomicU32,
    /// The furthest draw the frontier was moved for: the chunk that holds it is read again only by a later one.
    through_done: AtomicU64,
    blocks_done: AtomicU32,
    children_done: AtomicU32,
    sw: Option<sw::RegionProof>,
}

impl Region {
    fn new(base: u64, end: u64, sums: Sums, mut parts: Parts) -> Self {
        parts.blocks.sort_by_key(|block| block.packet);
        parts.children.sort_by_key(|child| child.0);
        parts.draws.sort_unstable();
        parts.draws.dedup();
        let any_draws = parts.draws_lost.is_some() || !parts.draws.is_empty() || parts.children.iter().any(|(_, child)| child.any_draws);
        Self {
            base, end, first: sums.first, sums: sums.sums.into(), blocks: parts.blocks.into(), children: parts.children.into(),
            draws: parts.draws.into(), draws_lost: parts.draws_lost, any_draws,
            chunks_done: AtomicU32::new(0), through_done: AtomicU64::new(0), blocks_done: AtomicU32::new(0), children_done: AtomicU32::new(0),
            sw: None,
        }
    }

    /// The draws of the region in front of `before` and of the buffers it ran there, each with the key of its
    /// execution (`site` names the entry and the call path the region itself ran under). Returns false when the
    /// visitor stopped.
    fn visit_draws(&self, before: u64, site: &reach::DrawKey, f: &mut dyn FnMut(Option<reach::DrawKey>) -> bool) -> bool {
        if !self.any_draws { return true; }
        if self.draws_lost.is_some_and(|from| from < before) && !f(None) { return false; }
        for (ordinal, &at) in self.draws.iter().take_while(|&&at| at < before).enumerate() {
            if !f(Some(site.at(at, ordinal))) { return false; }
        }
        for (anchor, child) in self.children.iter().take_while(|child| child.0 < before) {
            // The call path is as deep as the buffers are followed (`MAX_DEPTH`): one that is not is not named.
            let Some(inner) = site.child(*anchor) else { f(None); return false; };
            if !child.visit_draws(u64::MAX, &inner, f) { return false; }
        }
        true
    }

    /// Names the part of this region covered by a walk and the draws of its calls in that span.
    fn visit_walk_draws(
        &self, span: &Range<u64>, site: Option<reach::DrawKey>,
        charge: &mut dyn FnMut() -> bool,
        f: &mut dyn FnMut(Option<reach::DrawKey>) -> bool,
    ) -> bool {
        if !charge() { return false; }
        if !self.any_draws { return true; }
        if self.draws_lost.is_some_and(|from| from < span.end) && !f(None) { return false; }
        let first = self.draws.partition_point(|&at| at < span.start);
        for (offset, &at) in self.draws[first..].iter().take_while(|&&at| at < span.end).enumerate() {
            if !charge() || !f(site.map(|site| site.at(at, first + offset))) { return false; }
        }
        let first = self.children.partition_point(|&(at, _)| at < span.start);
        for (at, child) in self.children[first..].iter().take_while(|child| child.0 < span.end) {
            let inner = site.and_then(|site| site.child(*at));
            if !child.visit_walk_draws(&(child.base..child.end), inner, charge, f) { return false; }
        }
        true
    }

    /// Every range of guest memory a recheck of the region reads: its words, its 0x9F tables and its buffers'.
    fn collect_ranges(&self, out: &mut Vec<Range<u64>>) {
        out.push(self.base..self.end);
        out.extend(self.blocks.iter().filter(|block| block.count != 0)
            .map(|block| block.table..block.table.saturating_add(u64::from(block.count) * 8)));
        for (_, child) in self.children.iter() { child.collect_ranges(out); }
    }

    fn chunk(&self, address: u64) -> usize {
        (address >> CHUNK_SHIFT).saturating_sub(self.first) as usize
    }

    /// Reads again everything in stream order before the packet at `through` (`u64::MAX`: everything).
    fn verify(&self, through: u64, mode: Reread, reads: &mut Reads) -> Result<(), Fail> {
        let whole = through == u64::MAX;
        let need = if whole { self.sums.len() } else if through < self.base { 0 } else { (self.chunk(through) + 1).min(self.sums.len()) };
        let from = match mode {
            // A draw at or before the furthest one checked was read up to itself then.
            Reread::Advance if through <= self.through_done.load(Acquire) => need,
            Reread::Advance => self.chunks_done.load(Acquire) as usize,
            Reread::Fresh => 0,
            Reread::From(floor) => (self.chunks_done.load(Acquire) as usize).min(self.chunk(floor)),
        };
        // The chunk that holds the draw also holds words after it that are not consumed yet: the frontier
        // stops before that chunk, so the next draw reads it again.
        let passed = if whole || through < self.base || self.chunk(through) >= self.sums.len() { need } else { self.chunk(through) };
        if from < need {
            self.read_chunks(from, need, reads)?;
            if mode == Reread::Advance {
                self.chunks_done.fetch_max(passed as u32, Release);
                self.through_done.fetch_max(through, Release);
            }
        }
        let need = if whole { self.blocks.len() } else { self.blocks.partition_point(|block| block.packet < through) };
        let from = match mode {
            Reread::Advance => self.blocks_done.load(Acquire) as usize,
            Reread::Fresh => 0,
            Reread::From(floor) => (self.blocks_done.load(Acquire) as usize).min(self.blocks.partition_point(|block| block.packet < floor)),
        };
        if from < need {
            for block in &self.blocks[from..need] {
                reads.blocks += 1;
                indirect::recheck(block).map_err(|_| Fail::Block)?;
            }
            if mode == Reread::Advance { self.blocks_done.fetch_max(need as u32, Release); }
        }
        let need = if whole { self.children.len() } else { self.children.partition_point(|child| child.0 < through) };
        let from = match mode {
            Reread::Advance => self.children_done.load(Acquire) as usize,
            Reread::Fresh => 0,
            Reread::From(floor) => (self.children_done.load(Acquire) as usize).min(self.children.partition_point(|child| child.0 < floor)),
        };
        if from < need {
            for (anchor, child) in &self.children[from..need] {
                // An indirect buffer was run before the packet after it: all of it counts.
                let inner = match mode {
                    Reread::From(floor) if *anchor < floor => Reread::From(u64::MAX),
                    Reread::From(_) => Reread::Fresh,
                    other => other,
                };
                child.verify(u64::MAX, inner, reads)?;
            }
            if mode == Reread::Advance { self.children_done.fetch_max(need as u32, Release); }
        }
        Ok(())
    }

    /// Chunks `from..to` against their sums. An unreadable chunk counts as changed.
    fn read_chunks(&self, from: usize, to: usize, reads: &mut Reads) -> Result<(), Fail> {
        let mut buffer = [0u32; 1024];
        let low = (self.base).max((self.first + from as u64) << CHUNK_SHIFT);
        let high = self.end.min((self.first + to as u64) << CHUNK_SHIFT);
        let mut at = low;
        while at < high {
            let stop = (((at >> 12) + 1) << 12).min(high);
            let n = ((stop - at) / 4) as usize;
            let mut read = Err(StampRefusal::Unreadable);
            for _ in 0..RETRIES {
                read = read_words(at, &mut buffer[..n], MAP_GEN.load(Acquire));
                if read != Err(StampRefusal::Mapping) { break; }
            }
            if read.is_err() { return Err(Fail::Stream); }
            reads.words += n as u64;
            let mut piece = at;
            while piece < stop {
                let chunk_end = (((piece >> CHUNK_SHIFT) + 1) << CHUNK_SHIFT).min(stop);
                let words = &buffer[((piece - at) / 4) as usize..((chunk_end - at) / 4) as usize];
                if words_hash(piece, words) != self.sums[((piece >> CHUNK_SHIFT) - self.first) as usize] { return Err(Fail::Stream); }
                piece = chunk_end;
            }
            at = stop;
        }
        Ok(())
    }
}

/// One folded graphics entry: its words, its place in the fold's order, and the entry folded before it.
pub(in crate::gpu) struct Stream {
    region: Arc<Region>,
    ordinal: u64,
    prev: Option<Arc<Stream>>,
    depth: u32,
    /// The submission (its sequence on the graphics queue) the entry came in.
    sequence: u64,
    /// The entry's index in that submission.
    index: u32,
    /// The entry, or one folded before it and still linked, holds a draw or a dispatch.
    draws_any: bool,
    /// Draws that ran before this entry and are not in the trail: per queue, the newest submission that holds some
    /// (refused entries, compute entries, entries dropped from the trail). They block until proven complete.
    unlisted: Option<Arc<[(u32, u64)]>>,
    /// The first draw (address << 8 | refusal code) at which a recheck of this entry failed; every draw
    /// from there on is refused by that name.
    failed: AtomicU64,
}

impl Stream {
    fn new(
        region: Arc<Region>, ordinal: u64, prev: Option<Arc<Stream>>, sequence: u64, index: u32,
        unlisted: Option<Arc<[(u32, u64)]>>,
    ) -> Self {
        let (prev, depth) = match prev {
            Some(prev) if prev.depth + 1 < TRAIL => { let depth = prev.depth + 1; (Some(prev), depth) }
            _ => (None, 0),
        };
        let draws_any = region.any_draws || prev.as_ref().is_some_and(|prev| prev.draws_any);
        Self { region, ordinal, prev, depth, sequence, index, draws_any, unlisted, failed: AtomicU64::new(u64::MAX) }
    }

    /// The key prefix of this entry's own words: its submission and its place in it.
    fn site(&self) -> reach::DrawKey {
        reach::DrawKey { sequence: self.sequence, entry: self.index, ..reach::DrawKey::default() }
    }

    /// Names every draw and dispatch ordered before the draw at `draw`: those of this entry in front of it, and
    /// those of every entry linked before it, down to the first whose submission is proven complete. `None`: one
    /// that cannot be named (a list that was lost, a submission with draws that are not linked, too many entries).
    /// Stops when `f` returns false.
    fn visit_earlier(
        &self, draw: u64, facts: Option<&reach::Pinned>, scored: bool, f: &mut dyn FnMut(Option<reach::DrawKey>) -> bool,
    ) {
        let complete_through = |queue| facts.map_or(0, |facts| facts.complete_through(queue));
        let before = if (self.region.base..self.region.end).contains(&draw) { draw } else { u64::MAX };
        if !self.region.visit_draws(before, &self.site(), f) { return; }
        if let Some(unlisted) = &self.unlisted {
            for &(queue, sequence) in unlisted.iter() {
                if sequence > complete_through(queue) {
                    if scored && queue != crate::gpu::GFX { bump(REACH_UNLISTED_QUEUE, 1); }
                    f(None);
                    return;
                }
            }
        }
        // Submissions applied since this stream was made: the lookup, not the stream, decides what is proven complete.
        // The graphics queue applies in order, so its later entries run after every draw here and add nothing.
        // A busy list (a writer on another thread) is unknown, never a wait.
        let Some(live) = LIVE_UNLISTED.try_read().map(|live| live.clone()) else {
            f(None);
            return;
        };
        for &(queue, sequence) in live.iter().flat_map(|live| live.iter()) {
            if queue != crate::gpu::GFX && sequence > complete_through(queue) {
                if scored { bump(REACH_UNLISTED_QUEUE, 1); }
                f(None);
                return;
            }
        }
        let Some(first) = self.prev.as_ref().filter(|prev| prev.draws_any) else { return; };
        let complete = complete_through(crate::gpu::GFX);
        let (mut node, mut hops) = (Some(first), 0u32);
        while let Some(entry) = node {
            // Nothing at or before an entry that holds no draw lists one.
            if !entry.draws_any || entry.sequence <= complete { return; }
            hops += 1;
            if hops > REACH_HOPS {
                if scored { bump(REACH_HOP_CAP, 1); }
                f(None);
                return;
            }
            if !entry.region.visit_draws(u64::MAX, &entry.site(), f) { return; }
            node = entry.prev.as_ref();
        }
    }

    /// Reads again the entries from the one that wrote a value (`origin`) up to this one, whole: they ran
    /// before this walk, and anything the console ordered before it into a word of theirs must show.
    fn stretch(&self, origin: u64, mode: Reread, reads: &mut Reads) -> Result<(), StampRefusal> {
        let inner = match mode { Reread::From(_) => Reread::From(u64::MAX), other => other };
        let mut node = self.prev.as_ref();
        while let Some(entry) = node {
            if entry.ordinal < origin { break; }
            entry.region.verify(u64::MAX, inner, reads)?;
            if entry.ordinal == origin { return Ok(()); }
            node = entry.prev.as_ref();
        }
        Err(StampRefusal::StretchLost)
    }
}

impl Drop for Stream {
    /// Unlinks the trail one entry at a time: a recursive drop of up to `TRAIL` links overflows the stack.
    fn drop(&mut self) {
        let mut next = self.prev.take();
        while let Some(link) = next {
            next = Arc::into_inner(link).and_then(|mut entry| entry.prev.take());
        }
    }
}

struct Fold {
    val: Val,
    stack: Vec<Val>,
    below: Option<StampRefusal>,
    last: Option<u64>,
    writes: Writes,
    /// Set when an entry or submission that ran (or will run) wrote memory that cannot be named: a refused
    /// entry whose words could not be read or walked, a compute entry that could not be walked, an indirect
    /// buffer or a branch. From then on no later read is provable, so every later entry is refused
    /// (`clip_stamp_writes_unknown`). Kept until the next arm. A release on the queue's `done` count would
    /// need it to mean the GPU finished, and it does not: the count moves when the command processor is
    /// through a submission, which can be before the GPU work and its deferred writes are (gpu/mod.rs, `done`
    /// is bumped unless `throttle()` or `waits_for_completion`).
    unknown: bool,
    /// The graphics entries folded so far (the next entry's ordinal minus one) and the last accepted one, to
    /// which a value's stretch (the words between its origin and a walk) links back.
    ordinal: u64,
    tail: Option<Arc<Stream>>,
    /// Per queue, the newest submission with a draw or dispatch that no later stream lists.
    unlisted: Option<Arc<[(u32, u64)]>>,
}

impl Fold {
    const fn new() -> Self {
        Self {
            val: Val::Unknown(StampRefusal::Unseeded), stack: Vec::new(), below: None, last: None, writes: Writes::new(),
            unknown: false, ordinal: 0, tail: None, unlisted: None,
        }
    }

    /// A submission of `queue` holds draws that the trail does not list.
    fn note_unlisted(&mut self, queue: u32, sequence: u64) {
        let mut list: Vec<(u32, u64)> = self.unlisted.as_deref().map(<[_]>::to_vec).unwrap_or_default();
        match list.iter_mut().find(|entry| entry.0 == queue) {
            Some(entry) if entry.1 >= sequence => return,
            Some(entry) => entry.1 = sequence,
            None => list.push((queue, sequence)),
        }
        self.unlisted = Some(list.into());
        if let Some(mut live) = LIVE_UNLISTED.try_write() {
            *live = self.unlisted.clone();
        } else {
            sw::unknown_writes(EPOCH.load(Acquire));
            self.unknown = true;
        }
    }

    fn lose(&mut self, reason: StampRefusal) {
        self.val = Val::Unknown(reason);
        self.stack.clear();
        self.below = Some(reason);
    }

    fn push(&mut self) {
        if self.stack.len() == STACK {
            self.lose(StampRefusal::StackOverflow);
        } else {
            self.stack.push(self.val.clone());
        }
    }

    fn apply(&mut self, effect: &Effect, ordinal: u64) {
        match effect {
            Effect::Set(word, origin) => self.val = Val::Word(*word, origin.clone(), ordinal),
            Effect::Clear => self.val = Val::Default,
            Effect::Push => self.push(),
            Effect::Pop => {
                self.val = match self.stack.pop() {
                    Some(value) => value,
                    None => Val::Unknown(self.below.unwrap_or(StampRefusal::PopEmpty)),
                };
            }
            Effect::PushClear => {
                self.push();
                self.val = Val::Default;
            }
            Effect::Unknown(reason) => self.val = Val::Unknown(*reason),
            Effect::Lost(reason) => self.lose(*reason),
        }
    }
}

// ---------------------------------------------------------------------------
// Prepare (submitting thread, before the queue lock)

pub(in crate::gpu) struct Prepared {
    epoch: u64,
    entries: Vec<EntryResult>,
    /// A compute queue's submission: its packets are never folded, only their memory writes are kept.
    compute: bool,
    queue: u32,
    sw: Option<(sw::Budget, Option<StampRefusal>)>,
    /// UE's record checks for this submission (`ue::submit`): decided at apply, before SW folds the entries.
    ue: RefCell<ue::submit::Ue>,
}

/// The sealed walks of a batch: each one's accepted ordinal, span and stamp cell.
pub(in crate::gpu) type Walks<'a> = &'a dyn Fn(&mut dyn FnMut(u32, Range<u64>, &StampCell));

struct EntryResult {
    map_gen: u64,
    outcome: Folded,
    /// The memory writes of an entry that was refused (or never folded, a compute entry). Taken by a raw
    /// walk of its headers, for the write targets only.
    shadow: Option<Shadow>,
    /// The construction the entry ran, kept by prepare for `apply_walks` (the getter's first use), if it has one.
    claim: Option<sw::life::Claim>,
    /// The entry was refused as `clip_stamp_unmapped_entry` only because its pass has no record yet: it holds the
    /// submission claim of a construction that was sealed from the game's own words (root and children). Its words
    /// are as readable as any refused entry's, so its writes are walked like theirs. Every other unmapped entry (no
    /// construction at its base, an empty or overflowing span, a child with no construction) stays unproven.
    record_missing: bool,
}

/// What the packets of an entry that was not folded write.
enum Shadow {
    /// The writes, and whether the words hold a draw or a dispatch (whose shaders may store).
    Known(Vec<Range<u64>>, bool),
    /// The words could not be read or walked: the entry may have written anywhere.
    Unknown,
}

/// What one entry's packets do: effects on the clip register, the 0x9F blocks that were read and
/// changed nothing (rechecked at use all the same), the memory the entry's packets write, and the
/// memory the fold read (the entry's own words, the indirect buffers it followed and every pair table).
/// An effect of a followed buffer sits at the address of the packet that ran it.
struct Done {
    effects: Vec<(u64, Effect)>,
    seen: Vec<(u64, Arc<PairBlock>)>,
    writes: Vec<Range<u64>>,
    reads: Vec<Range<u64>>,
    /// The entry holds a packet that runs words this fold could not read (an unreadable or too deep
    /// indirect buffer, a branch whose condition is not in game words, a rewind, an unknown opcode) or
    /// whose header changed since the emit: what it writes is unknown.
    blind: bool,
    /// Its words, hashed per chunk, and the 0x9F blocks and indirect buffers inside it.
    region: Arc<Region>,
}

#[derive(Clone, Copy)]
struct Form {
    addr: u64,
    kind: Kind,
    aux: u32,
    head: [u32; HEAD_WORDS],
    len: usize,
    // A SET covering the clip register: the word it stores.
    value: u32,
}

#[derive(Clone, Copy)]
struct HookReceipt {
    block: u64,
    pairs: u64,
    pair: u32,
    word: u32,
    data_cb: u64,
    data_begin: u64,
    data_end: u64,
    used: bool,
}

#[cfg(test)]
pub(in crate::gpu) fn prepare(queue: u32, buffers: &[(u64, u32)]) -> Prepared {
    prepare_call(queue, buffers, GameCall::None)
}

/// `prepare` with the title's own words of the submit call (`call`): UE's and SW's game-order receipt is read from them.
pub(in crate::gpu) fn prepare_call(queue: u32, buffers: &[(u64, u32)], call: GameCall) -> Prepared {
    let epoch = EPOCH.load(Relaxed);
    let none = Prepared { epoch: 0, entries: Vec::new(), compute: false, queue, sw: None, ue: Default::default() };
    if epoch == 0 { return none; }
    let Some(table) = TABLE.get() else { return none; };
    let start = flightrec::now();
    if !sw::legacy() {
        let compute = queue != crate::gpu::GFX;
        // The game's receipt of this call (graphics only), read before SW's prepare asks for each entry's occurrence.
        let built = (!compute).then(|| ue::serial::build(epoch, call, buffers));
        let (entries, budget, suffix) = match &built {
            Some(built) => ue::serial::with_receipt(built, || sw::prepare_bounded(table, queue, buffers, epoch)),
            None => sw::prepare_bounded(table, queue, buffers, epoch),
        };
        if sw::live(epoch) {
            if compute {
                bump(COMPUTE_ENTRIES, entries.len() as u64);
                bump(COMPUTE_BLIND_TICKS, flightrec::now().saturating_sub(start));
            } else {
                bump(PREPARE_TICKS, flightrec::now().saturating_sub(start));
            }
        }
        let ue = ue::submit::prepare(epoch, queue, buffers, entries.len(), built);
        return Prepared { epoch, entries, compute, queue, sw: Some((budget, suffix)), ue: RefCell::new(ue) };
    }
    if queue != crate::gpu::GFX {
        // A compute queue's packets are never folded. They still write memory, and a later graphics entry
        // may have read what they write: the headers are walked for the write targets only.
        let entries = SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            buffers.iter().map(|&(base, words)| EntryResult {
                map_gen: 0, outcome: Err(StampRefusal::Unapplied), shadow: Some(entry_writes(base, words, &mut scratch)),
                claim: None, record_missing: false,
            }).collect::<Vec<_>>()
        });
        bump(COMPUTE_ENTRIES, buffers.len() as u64);
        bump(COMPUTE_BLIND_TICKS, flightrec::now().saturating_sub(start));
        return Prepared { epoch, entries, compute: true, queue, sw: None, ue: Default::default() };
    }
    let entries = SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        buffers.iter().map(|&(base, words)| {
            let mut result = prepare_entry(table, base, words, &mut scratch);
            // A refused entry still runs. Whatever it writes is kept from its words, or the writes become unknown.
            // (Without the image or after a lost hook every entry of the window is refused whatever it holds,
            // so nothing is credited that a write could undo.)
            if matches!(result.outcome, Err(reason) if !matches!(reason, StampRefusal::Image | StampRefusal::HookLost)) {
                let walked = flightrec::now();
                result.shadow = Some(entry_writes(base, words, &mut scratch));
                bump(GFX_SHADOW_TICKS, flightrec::now().saturating_sub(walked));
            }
            result
        }).collect::<Vec<_>>()
    });
    bump(ENTRIES, buffers.len() as u64);
    bump(ENTRIES_REFUSED, entries.iter().filter(|entry| entry.outcome.is_err()).count() as u64);
    bump(PREPARE_TICKS, flightrec::now().saturating_sub(start));
    Prepared { epoch, entries, compute: false, queue, sw: None, ue: Default::default() }
}

fn refuse(map_gen: u64, reason: StampRefusal) -> EntryResult {
    EntryResult { map_gen, outcome: Err(reason), shadow: None, claim: None, record_missing: false }
}

/// The memory the packets of the entry at `base` (`words` dwords) write, from a raw walk of its headers
/// that collects the write targets only. The words are read at one mapping generation. Indirect buffers
/// and branches whose target and condition are game words are followed (bounded in depth and words). Any
/// entry whose words cannot be read, or whose headers cannot be walked to the end, or that runs words this
/// walk cannot read (an unreadable target, a branch whose condition is not in game words, a rewind, an
/// opcode not proven write-free), may have written anywhere: `Unknown`.
fn entry_writes(base: u64, words: u32, scratch: &mut Scratch) -> Shadow {
    let blind = |_: bool| { bump(BLIND_UNKNOWN, 1); Shadow::Unknown };
    bump(BLIND_ENTRIES, 1);
    if words == 0 { return Shadow::Known(Vec::new(), false); }
    let bytes = u64::from(words) * 4;
    if base & 3 != 0 || base.checked_add(bytes).is_none() || bytes > GAP_LIMIT_BYTES { return blind(true); }
    for attempt in 0..RETRIES {
        let map_gen = MAP_GEN.load(Acquire);
        scratch.words.clear();
        scratch.words.resize(words as usize, 0);
        let mut read = Ok(());
        for (i, chunk) in scratch.words.chunks_mut(GAP_CHUNK_WORDS).enumerate() {
            read = read_words(base + (i * GAP_CHUNK_WORDS) as u64 * 4, chunk, map_gen);
            if read.is_err() { break; }
        }
        match read {
            Err(StampRefusal::Mapping) if attempt + 1 != RETRIES => continue,
            Err(_) => return blind(true),
            Ok(()) => {}
        }
        let (mut forms, mut packets) = (Vec::new(), 0u64);
        if walk_gap(base, &scratch.words, &mut forms, &mut packets).is_err() { return blind(true); }
        let (mut writes, mut budget, mut draws) = (Vec::new(), MAX_CHAIN_WORDS, false);
        if collect_writes(&forms, map_gen, 0, &mut budget, &mut writes, &mut draws).is_err() { return blind(true); }
        return Shadow::Known(writes, draws);
    }
    unreachable!("the last attempt returns")
}

/// Where a packet that runs other words goes: `Ok(None)` when it goes nowhere (a branch with no target),
/// `Ok(Some((target, size in dwords, chain)))` otherwise. `Err` when the packet's words do not say. A
/// chained buffer (`chain`) is continued in and the words after the packet never run; a called one
/// returns. The target and size are game words: an INDIRECT_BUFFER's own (cp.rs:10814-10821), or the
/// private BRANCH is never followed: its mode field has no proven PS5 meaning (the old core's reading of it,
/// cp.rs:11985-12004, is not evidence of what the console does), so it refuses by name, mask or not.
fn jump_of(form: &Form) -> Result<Option<(u64, u32, bool)>, StampRefusal> {
    if form.kind == Kind::Branch { return Err(StampRefusal::Branch); }
    if form.head[0] & 1 != 0 { return Err(StampRefusal::Predicated); }
    match form.kind {
        Kind::Indirect => {
            if form.len < 4 { return Err(StampRefusal::Indirect); }
            let control = form.head[3];
            let target = u64::from(form.head[1] & !3) | u64::from(form.head[2]) << 32;
            Ok(Some((target, control & 0xf_ffff, control & (1 << 20) != 0)))
        }
        _ => Err(StampRefusal::Indirect),
    }
}

/// The memory the packets in `forms` write, with every indirect buffer and provable branch followed. `Err`:
/// something ran that cannot be named (it may have written anywhere). The words after a chained buffer are
/// kept as writes all the same: more writes only refuse more.
fn collect_writes(
    forms: &[Form], map_gen: u64, depth: u32, budget: &mut u64, writes: &mut Vec<Range<u64>>, draws: &mut bool,
) -> Result<(), ()> {
    for form in forms {
        match form.kind {
            Kind::Draw => *draws = true,
            Kind::MemWrite => writes.push(memory_target(form).ok_or(())?),
            Kind::Indirect | Kind::Branch => match jump_of(form) {
                Err(_) => return Err(()),
                Ok(None) => {}
                Ok(Some((target, size, _))) => follow_writes(target, size, map_gen, depth, budget, writes, draws)?,
            },
            Kind::Rewind | Kind::Changed | Kind::Unknown | Kind::WaitWrite => return Err(()),
            _ => {}
        }
    }
    Ok(())
}

fn follow_writes(
    target: u64, size: u32, map_gen: u64, depth: u32, budget: &mut u64, writes: &mut Vec<Range<u64>>, draws: &mut bool,
) -> Result<(), ()> {
    if size == 0 { return Ok(()); }
    let bytes = u64::from(size) * 4;
    if depth >= MAX_DEPTH || target == 0 || target & 3 != 0 || target.checked_add(bytes).is_none() || bytes > GAP_LIMIT_BYTES
        || u64::from(size) > *budget
    {
        return Err(());
    }
    *budget -= u64::from(size);
    let mut words = vec![0u32; size as usize];
    for (i, chunk) in words.chunks_mut(GAP_CHUNK_WORDS).enumerate() {
        read_words(target + (i * GAP_CHUNK_WORDS) as u64 * 4, chunk, map_gen).map_err(|_| ())?;
    }
    let (mut forms, mut packets) = (Vec::new(), 0u64);
    walk_gap(target, &words, &mut forms, &mut packets).map_err(|_| ())?;
    collect_writes(&forms, map_gen, depth + 1, budget, writes, draws)
}

fn prepare_entry(table: &'static Table, base: u64, words: u32, scratch: &mut Scratch) -> EntryResult {
    let epoch = EPOCH.load(Acquire);
    if !ue::active(epoch) { return refuse(0, StampRefusal::Unapplied); }
    let first_gen = MAP_GEN.load(Acquire);
    if !READY.load(Relaxed) { return refuse(first_gen, StampRefusal::Image); }
    if LOST.load(Relaxed) { return refuse(first_gen, StampRefusal::HookLost); }
    let Some(end) = base.checked_add(u64::from(words) * 4).filter(|&end| words != 0 && end > base) else {
        let cause = if words == 0 { UnmappedEntry::EmptySpan } else { UnmappedEntry::SpanOverflow };
        return refuse_unmapped(epoch, first_gen, cause);
    };
    let slot = match table.by_base(base) {
        Ok(slot) => slot,
        Err(cause) => return refuse_unmapped(epoch, first_gen, cause),
    };
    let generation = slot.generation.load(Acquire);
    if generation == 0 { return refuse_unmapped(epoch, first_gen, UnmappedEntry::ZeroGeneration); }
    if let Some(reason) = StampRefusal::from_code(slot.failed.load(Relaxed)) {
        if reason == StampRefusal::UnmappedEntry { return refuse_unmapped(epoch, first_gen, UnmappedEntry::DuplicateBase); }
        return refuse(first_gen, reason);
    }
    let won = slot.submitted.compare_exchange(0, generation, Relaxed, Relaxed).is_ok();
    // The construction this prepare found, for the winner and the loser alike: apply notes the first use on it.
    let mut claim = if sw::legacy() { None } else { sw::life::claim(slot, epoch, generation, base..end, won) };
    if !won { return EntryResult { claim, ..refuse(first_gen, StampRefusal::Resubmitted) }; }
    for attempt in 0..RETRIES {
        let map_gen = MAP_GEN.load(Acquire);
        sw::clear_record_missing();
        sw::life::clear_sealed_kids();
        match fold_entry(slot, generation, base, end, map_gen, scratch, false, true) {
            Err(StampRefusal::Mapping) if attempt + 1 != RETRIES => continue,
            outcome => {
                if AUDIT.load(Relaxed) && outcome.is_ok() { audit_entry(slot, generation, base, end, map_gen, scratch, &outcome); }
                let record_missing = sw::record_missing()
                    && matches!(outcome, Err(StampRefusal::UnmappedEntry)) && claim.as_ref().is_some_and(sw::life::Claim::won);
                // The children the fold sealed ran through this entry: each is a use of its own that did not win.
                if let Some(claim) = claim.as_mut() { claim.add_kids(sw::life::take_sealed_kids()); }
                return EntryResult { map_gen, outcome, shadow: None, claim, record_missing };
            }
        }
    }
    unreachable!("the last attempt returns")
}

fn refuse_unmapped(epoch: u64, map_gen: u64, cause: UnmappedEntry) -> EntryResult {
    if ue::active(epoch) { UNMAPPED[cause as usize].fetch_add(1, Relaxed); }
    refuse(map_gen, StampRefusal::UnmappedEntry)
}

fn read_words(at: u64, out: &mut [u32], map_gen: u64) -> Result<(), StampRefusal> {
    // SAFETY: a u32 slice is valid as bytes, and the copy fills it completely.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
    copy_checked_walk(at, bytes, map_gen).map_err(|error| {
        if error == GuestCopyError::Generation { StampRefusal::Mapping } else { StampRefusal::Unreadable }
    })
}

struct Run {
    start: u64,
    stop: u64,
    hash: u64,
}

/// The runs of the slot that touch `[base, end)`, in address order.
fn load_runs(slot: &Slot, base: u64, end: u64, runs: &mut Vec<Run>) {
    let count = slot.run_count.load(Acquire) as usize;
    runs.extend((0..count).map(|i| Run {
        start: slot.runs[i][0].load(Relaxed), stop: slot.runs[i][1].load(Relaxed), hash: slot.runs[i][2].load(Relaxed),
    }).filter(|run| run.stop > base && run.start < end && run.start < run.stop));
    runs.sort_unstable_by_key(|run| (run.start, run.stop));
}

fn merge(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for &(start, stop) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(stop),
            _ => merged.push((start, stop)),
        }
    }
    merged
}

/// The hook receipts of the slot, for the blocks of its command buffer.
fn load_hooks(slot: &Slot) -> Vec<HookReceipt> {
    let mut hooks = Vec::new();
    for i in 0..slot.hook_count.load(Acquire) as usize {
        let h = &slot.hooks[i];
        let packed = h[2].load(Relaxed);
        hooks.push(HookReceipt {
            block: h[0].load(Relaxed), pairs: h[1].load(Relaxed), pair: packed as u32, word: (packed >> 32) as u32,
            data_cb: h[3].load(Relaxed), data_begin: h[4].load(Relaxed), data_end: h[5].load(Relaxed), used: false,
        });
    }
    hooks
}

type Folded = Result<Done, StampRefusal>;

fn signature(folded: &Folded) -> Result<Vec<(u64, u8, u32)>, StampRefusal> {
    folded.as_ref().map(|done| done.effects.iter().map(|(at, effect)| match effect {
        Effect::Set(word, _) => (*at, 0, *word),
        Effect::Clear => (*at, 1, 0),
        Effect::Push => (*at, 2, 0),
        Effect::Pop => (*at, 3, 0),
        Effect::PushClear => (*at, 4, 0),
        Effect::Unknown(reason) => (*at, 5, *reason as u32),
        Effect::Lost(reason) => (*at, 6, *reason as u32),
    }).collect()).map_err(|reason| *reason)
}

fn audit_entry(slot: &Slot, generation: u64, base: u64, end: u64, map_gen: u64, scratch: &mut Scratch, found: &Folded) {
    let start = flightrec::now();
    let audited = fold_entry(slot, generation, base, end, map_gen, scratch, true, false);
    bump(AUDIT_TICKS, flightrec::now().saturating_sub(start));
    bump(AUDIT_ENTRIES, 1);
    // A read that raced a mapping change says nothing about the packets.
    if !matches!(audited, Err(StampRefusal::Mapping)) && signature(&audited) != signature(found) { bump(AUDIT_MISMATCH, 1); }
}

/// Reads the words of every run again and compares each with the hash taken at emit. Returns the runs
/// that match, the runs that do not (or that leave the entry), the words read, and the runs that were read
/// and did not match (their words are in `sums` already). `exempt` are the addresses (sorted) of words the
/// title updates in place by contract and the fold reads afresh. Every word read is also added to `sums`.
fn verify_runs(
    runs: &[Run], exempt: &[u64], entry: Range<u64>, map_gen: u64, scratch: &mut Scratch, sums: &mut Sums,
) -> Result<(Vec<(u64, u64)>, Vec<(u64, u64)>, u64, Vec<(u64, u64)>), StampRefusal> {
    let (mut good, mut bad, mut total, mut mismatched) = (Vec::new(), Vec::new(), 0u64, Vec::new());
    // The furthest stop of the runs before (`runs` is sorted by start).
    let mut reach = 0u64;
    for (i, run) in runs.iter().enumerate() {
        let bytes = run.stop - run.start;
        // A run that overlaps another (the title moved its cursor back) cannot vouch for its words alone:
        // a matching run would hide the receipts of the run it overlaps. Both are decoded raw.
        let overlaps = reach > run.start || runs.get(i + 1).is_some_and(|next| next.start < run.stop);
        reach = reach.max(run.stop);
        if overlaps || run.start < entry.start || run.stop > entry.end || (run.start | run.stop) & 3 != 0 || bytes > GAP_LIMIT_BYTES {
            bad.push((run.start, run.stop));
            continue;
        }
        let words = (bytes / 4) as usize;
        if scratch.words.len() < words.min(GAP_CHUNK_WORDS) { scratch.words.resize(words.min(GAP_CHUNK_WORDS), 0); }
        let mut next = exempt.partition_point(|&at| at < run.start);
        let (mut sum, mut done) = (0u64, 0usize);
        while done < words {
            let n = (words - done).min(GAP_CHUNK_WORDS);
            let at = run.start + done as u64 * 4;
            let chunk = &mut scratch.words[..n];
            read_words(at, chunk, map_gen)?;
            sum = sum.wrapping_add(sums.add(at, chunk));
            let chunk_end = at + n as u64 * 4;
            while let Some(&word_at) = exempt.get(next).filter(|&&word_at| word_at < chunk_end) {
                if word_at >= at && word_at & 3 == 0 {
                    sum = sum.wrapping_sub(word_term(word_at, chunk[((word_at - at) / 4) as usize]));
                }
                next += 1;
            }
            done += n;
        }
        total += words as u64;
        if sum == run.hash {
            good.push((run.start, run.stop));
        } else {
            bad.push((run.start, run.stop));
            mismatched.push((run.start, run.stop));
        }
    }
    Ok((good, bad, total, mismatched))
}

/// With `full` every word is raw: the whole entry is one gap, no run or receipt is used and every
/// header is decoded. `count` adds to the row's counters.
fn fold_entry(
    slot: &Slot, generation: u64, base: u64, end: u64, map_gen: u64, scratch: &mut Scratch, full: bool, count: bool,
) -> Folded {
    if !sw::legacy() { return sw::fold_entry(slot, generation, base, end, map_gen); }
    if end > slot.end.load(Relaxed) { return Err(StampRefusal::Grown); }
    let cb = slot.cb.load(Relaxed);
    let header = checked::<24>(cb, map_gen).ok_or_else(|| {
        if MAP_GEN.load(Acquire) != map_gen { StampRefusal::Mapping } else { StampRefusal::Unreadable }
    })?;
    if qword(&header, 0) != base || qword(&header, 8) != slot.end.load(Relaxed) || qword(&header, 16) != end {
        return Err(StampRefusal::Grown);
    }
    let mut runs: Vec<Run> = Vec::new();
    if !full { load_runs(slot, base, end, &mut runs); }
    let mut forms: Vec<Form> = Vec::new();
    let mut receipts: Vec<(u64, u64)> = Vec::new();
    for i in 0..if full { 0 } else { slot.receipt_count.load(Acquire) as usize } {
        let packet = slot.receipts[i][0].load(Relaxed);
        if packet >= base && packet + 4 <= end { receipts.push((packet, slot.receipts[i][1].load(Relaxed))); }
    }
    let mut hooks = load_hooks(slot);
    std::sync::atomic::fence(Acquire);
    if slot.generation.load(Acquire) != generation { return Err(StampRefusal::Grown); }
    if let Some(reason) = StampRefusal::from_code(slot.failed.load(Relaxed)) { return Err(reason); }
    // The latest receipt of an address stands.
    receipts.sort_by_key(|&(packet, _)| packet);
    let mut kept: Vec<(u64, u64)> = Vec::with_capacity(receipts.len());
    for receipt in receipts {
        match kept.last_mut() {
            Some(last) if last.0 == receipt.0 => *last = receipt,
            _ => kept.push(receipt),
        }
    }
    // The words of the runs, read again: a run whose words are not the ones emitted is decoded like raw words.
    let mut good: Vec<(u64, u64)> = Vec::new();
    let mut rewritten: Vec<(u64, u64)> = Vec::new();
    let mut mismatched: Vec<(u64, u64)> = Vec::new();
    let mut sums = Sums::new(base, end);
    if !full {
        let exempt: Vec<u64> = kept.iter().filter(|(_, packed)| (packed >> 32) as u8 == Kind::Load as u8)
            .map(|&(packet, _)| packet + 12).collect();
        let start = flightrec::now();
        let verified = verify_runs(&runs, &exempt, base..end, map_gen, scratch, &mut sums);
        if count { bump(VERIFY_TICKS, flightrec::now().saturating_sub(start)); }
        let (matching, bad, words, read_bad) = verified?;
        mismatched = read_bad;
        if count {
            bump(VERIFY_WORDS, words);
            bump(HLE_RUNS, runs.len() as u64);
            bump(RUNS_REWRITTEN, bad.len() as u64);
        }
        good = merge(&matching);
        rewritten = bad;
        // Receipts inside a rewritten run are not trusted: the decode of its words stands in for them.
        kept.retain(|&(packet, _)| !rewritten.iter().any(|&(start, stop)| start <= packet && packet < stop));
    }
    for (packet, packed) in kept {
        let header = packed as u32;
        let kind = Kind::from_u8((packed >> 32) as u8).ok_or(StampRefusal::HeaderChanged)?;
        let aux = (packed >> 40) as u32;
        // The packet's words now: header, payload head, and the SET's word.
        let avail = ((end - packet) / 4) as usize;
        let mut head = [0u32; HEAD_WORDS];
        let len = avail.min(HEAD_WORDS);
        read_words(packet, &mut head[..len], map_gen)?;
        let n = (((head[0] >> 16) & 0x3fff) + 1) as usize;
        // Only the predicate bit may differ from what was emitted, and it is a named refusal.
        let same = (head[0] & !1) == (header & !1) && head[0] >> 30 == 3 && n + 1 <= avail
            && classify(head[0], &head[1..len.min(1 + n)])
                .is_some_and(|(now, now_aux)| now == kind && now_aux & AUX_MASK == aux & AUX_MASK);
        if !same {
            forms.push(Form { addr: packet, kind: Kind::Changed, aux: 0, head, len, value: 0 });
            continue;
        }
        let mut value = 0;
        if kind == Kind::Set {
            // head[0] is the header and head[1] the register offset: the first value is head[2].
            let index = (u32::from(CLIP_REGISTER) - aux) as usize + 2;
            value = if index < len { head[index] } else {
                let mut word = [0u32; 1];
                read_words(packet + index as u64 * 4, &mut word, map_gen)?;
                word[0]
            };
        }
        forms.push(Form { addr: packet, kind, aux, head, len, value });
    }
    if count { bump(RECEIPT_FORMS, forms.len() as u64); }
    // Words outside the verified runs are raw.
    let mut gap_words = 0u64;
    let mut gap_packets = 0u64;
    let mut cursor = base;
    let mut gaps: Vec<Range<u64>> = Vec::new();
    for &(start, stop) in &good {
        if start > cursor { gaps.push(cursor..start); }
        cursor = cursor.max(stop);
    }
    if cursor < end { gaps.push(cursor..end); }
    for gap in gaps {
        if gap.end - gap.start > GAP_LIMIT_BYTES { return Err(StampRefusal::Unreadable); }
        if (gap.start | gap.end) & 3 != 0 { return Err(StampRefusal::GapMisaligned); }
        let words = ((gap.end - gap.start) / 4) as usize;
        scratch.words.clear();
        scratch.words.resize(words, 0);
        for (i, chunk) in scratch.words.chunks_mut(GAP_CHUNK_WORDS).enumerate() {
            read_words(gap.start + (i * GAP_CHUNK_WORDS) as u64 * 4, chunk, map_gen)?;
        }
        gap_words += words as u64;
        for (i, chunk) in scratch.words.chunks(GAP_CHUNK_WORDS).enumerate() {
            sums.add_outside(gap.start + (i * GAP_CHUNK_WORDS) as u64 * 4, chunk, &mismatched);
        }
        walk_gap(gap.start, &scratch.words, &mut forms, &mut gap_packets).map_err(|reason| {
            // A packet of a rewritten run that cannot be classified is its own named refusal.
            let inside = rewritten.iter().any(|&(start, stop)| start < gap.end && gap.start < stop);
            if reason == StampRefusal::GapMisaligned && inside { StampRefusal::RunUnwalkable } else { reason }
        })?;
    }
    if count {
        bump(GAP_WORDS, gap_words);
        bump(GAP_PACKETS, gap_packets);
    }
    forms.sort_by_key(|form| form.addr);
    let span = slot.start.load(Relaxed)..slot.end.load(Relaxed);
    let mut folder = Folder { map_gen, pairs: &mut scratch.pairs, count, span, words_left: MAX_CHAIN_WORDS, writes: Vec::new(), reads: Vec::new() };
    let mut parts = Parts::default();
    if !full {
        // The draws and dispatches the HLE emitted: the verified runs are not decoded, so these are their packets.
        let start = slot.start.load(Relaxed);
        parts.draws_lost = Some(slot.draw_lost.load(Relaxed)).filter(|&mark| mark != 0).map(|mark| start + mark - 1);
        for i in 0..slot.draw_count.load(Acquire) as usize {
            let at = start + u64::from(slot.draws[i].load(Relaxed));
            if (base..end).contains(&at) { parts.draws.push(at); }
        }
    }
    let local = folder.region(&forms, &mut hooks, base..end, 0, &mut parts)?;
    // Something it ran could not be read: draws in it are not listed.
    parts.draws_lost = [parts.draws_lost, local.blind_at].into_iter().flatten().min();
    let (writes, followed) = (folder.writes, folder.reads);
    let mut done = Done {
        effects: local.effects, seen: local.seen, writes, reads: Vec::new(), blind: local.blind,
        region: Arc::new(Region::new(base, end, sums, parts)),
    };
    // The memory the fold read: the entry's own words (runs and gaps), the indirect buffers it followed and
    // every pair table.
    let mut reads = vec![base..end];
    reads.extend(followed);
    let blocks = done.effects.iter().filter_map(|(_, effect)| match effect {
        Effect::Set(_, Origin::Block(block)) => Some(block),
        _ => None,
    }).chain(done.seen.iter().map(|(_, block)| block));
    reads.extend(blocks.filter(|block| block.count != 0).map(|block| block.table..block.table.saturating_add(u64::from(block.count) * 8)));
    // A write of this entry into anything it read is refused at apply, after its writes are kept (a refusal
    // here would drop them, and a later entry could read what this one writes).
    done.reads = reads;
    if MAP_GEN.load(Acquire) != map_gen { return Err(StampRefusal::Mapping); }
    Ok(done)
}

/// Walks raw packet headers from `start`. Landing anywhere but the end refuses.
fn walk_gap(start: u64, words: &[u32], forms: &mut Vec<Form>, packets: &mut u64) -> Result<(), StampRefusal> {
    let mut i = 0usize;
    while i < words.len() {
        let header = words[i];
        *packets += 1;
        match header >> 30 {
            2 => i += 1,
            // The old core stops at a type-0 header: it is not skipped here.
            0 => return Err(StampRefusal::Type0),
            3 => {
                let count = (header >> 16) & 0x3fff;
                if count == 0x3fff {
                    i += 1;
                    continue;
                }
                let total = count as usize + 2;
                if i + total > words.len() { return Err(StampRefusal::GapMisaligned); }
                let payload = &words[i + 1..i + total];
                if let Some((kind, aux)) = classify(header, &payload[..payload.len().min(6)]) {
                    let mut head = [0u32; HEAD_WORDS];
                    let len = total.min(HEAD_WORDS);
                    head[..len].copy_from_slice(&words[i..i + len]);
                    let value = if kind == Kind::Set {
                        words[i + (u32::from(CLIP_REGISTER) - aux) as usize + 2]
                    } else { 0 };
                    forms.push(Form { addr: start + i as u64 * 4, kind, aux, head, len, value });
                }
                i += total;
            }
            _ => return Err(StampRefusal::GapMisaligned),
        }
    }
    if i != words.len() { return Err(StampRefusal::GapMisaligned); }
    Ok(())
}

/// The memory a packet writes, as wide as the packet can make it. An empty range: the packet writes none
/// (a RELEASE_MEM without data). None: the write range cannot be determined or represented.
fn memory_target(form: &Form) -> Option<Range<u64>> {
    let word = |index: usize| (index < form.len).then(|| form.head[index]);
    let payload = ((form.head[0] >> 16) & 0x3fff) as u64 + 1;
    let code = (form.head[0] >> 8) & 0xff;
    let ((low, high), bytes) = match code {
        code if code == op::WRITE_DATA => {
            if payload < 3 { return None; }
            ((word(2)?, word(3)?), (payload - 3) * 4)
        }
        code if code == op::COPY_DATA => ((word(4)?, word(5)?), 8),
        code if code == op::DMA_DATA => {
            let control = word(6)?;
            let mut bytes = u64::from(control & 0x03ff_ffff);
            if (1..4).contains(&bytes) {
                // The CP stores a dword for a fixed-destination immediate fill or a register/GDS source.
                let stores_dword = match (word(1)? >> 29) & 3 {
                    2 => control & (1 << 29) != 0,
                    0 | 3 => control & (1 << 26) != 0,
                    _ => true,
                };
                if stores_dword { bytes = 4; }
            }
            ((word(4)?, word(5)?), bytes)
        }
        // data_sel (bits 29..31 of the control word): 0 none, 1..=4 a label, timestamp or counter, 5 GDS
        // data to memory (the data low word's bits 16..31 are the dword count, as `release_mem` in
        // agc_cmd.rs emits it). 6 and 7 are not named: the words do not say.
        code if code == op::RELEASE_MEM => match word(2)? >> 29 {
            0 => return Some(0..0),
            1..=4 => ((word(3)? & !3, word(4)?), 8),
            5 => ((word(3)? & !3, word(4)?), u64::from(word(5)? >> 16).max(1) * 4),
            _ => return None,
        },
        // Event words, then the address: the largest dump an event makes is 16 render backends of 16 bytes.
        code if code == op::EVENT_WRITE => ((word(2)?, word(3)?), 256),
        // Control, poll address (2), reference, mask, then the write address.
        code if code == op::COND_WRITE => ((word(6)?, word(7)?), 8),
        ATOMIC_MEM => ((word(2)?, word(3)?), 8),
        code if code == op::NOP && form.head[1] == DS_MAGIC && form.head[2] == pop::LOD_STATS => {
            let (low, high) = (word(3)?, word(4)?);
            if low | high == 0 { return Some(0..0); }
            ((low, high), crate::gpu::lodstats::BUFFER_BYTES)
        }
        _ => return None,
    };
    if bytes == 0 { return Some(0..0); }
    let destination = u64::from(low) | u64::from(high) << 32;
    let end = destination.checked_add(bytes)?.checked_next_multiple_of(4)?;
    Some((destination & !3)..end)
}

/// What one folded region (an entry's own words, or an indirect buffer's) did.
struct Local {
    effects: Vec<(u64, Effect)>,
    seen: Vec<(u64, Arc<PairBlock>)>,
    /// Something in it ran words that could not be read: what it writes is unknown.
    blind: bool,
    /// The lowest address of a packet that ran words that could not be read.
    blind_at: Option<u64>,
}

/// What running one indirect buffer or branch target did: the effects, in order, of the words it ran.
#[derive(Default)]
struct Step {
    effects: Vec<Effect>,
    seen: Vec<(u64, Arc<PairBlock>)>,
    blind: bool,
    /// A chained buffer: the words after the packet never run.
    chain: bool,
}

/// The fold of one entry: its own region and every indirect buffer followed from it, within a depth and
/// a word budget. Everything it follows is read from game words; none of the old core's state is used.
struct Folder<'a> {
    map_gen: u64,
    pairs: &'a mut Vec<(u16, u32)>,
    count: bool,
    span: Range<u64>,
    words_left: u64,
    writes: Vec<Range<u64>>,
    /// The words of the buffers followed.
    reads: Vec<Range<u64>>,
}

impl Folder<'_> {
    /// Folds the packets `forms` (sorted by address) of one region. A hard `Err` refuses the whole entry
    /// (a mapping change, a write destination the words do not name); anything that only makes values or
    /// writes unknown is in the effects and `blind`.
    fn region(
        &mut self, forms: &[Form], hooks: &mut [HookReceipt], region: Range<u64>, depth: u32, parts: &mut Parts,
    ) -> Result<Local, StampRefusal> {
        let mut effects: Vec<(u64, Effect)> = Vec::new();
        let mut seen: Vec<(u64, Arc<PairBlock>)> = Vec::new();
        let mut conds: Vec<&Form> = Vec::new();
        let mut blind_at: Option<u64> = None;
        let mut ended: Option<u64> = None;
        for form in forms {
            let predicated = form.head[0] & 1 != 0;
            let mut blind = false;
            let effect = match form.kind {
                Kind::Set if predicated => Some(Effect::Unknown(StampRefusal::Predicated)),
                Kind::Set => {
                    // The packet's value word of the clip register: header, register offset, then the values from `aux`.
                    let word = form.addr + (u64::from(CLIP_REGISTER) - u64::from(form.aux) + 2) * 4;
                    Some(Effect::Set(form.value, Origin::Packet(word)))
                }
                Kind::Load if predicated => {
                    for hook in hooks.iter_mut().filter(|hook| hook.block == form.addr) { hook.used = true; }
                    Some(Effect::Unknown(StampRefusal::Predicated))
                }
                Kind::Load => {
                    let before = seen.len();
                    let effect = load_effect(form, hooks, &self.span, self.map_gen, self.pairs, self.count, &mut seen);
                    if let Some(Effect::Set(_, Origin::Block(block))) = &effect { parts.blocks.push(Arc::clone(block)); }
                    parts.blocks.extend(seen[before..].iter().map(|(_, block)| Arc::clone(block)));
                    effect
                }
                Kind::Clear if predicated => Some(Effect::Lost(StampRefusal::Predicated)),
                Kind::Clear => Some(Effect::Clear),
                Kind::Op if predicated => Some(Effect::Lost(StampRefusal::Predicated)),
                Kind::Op => match form.aux {
                    0 => Some(Effect::Clear),
                    1 => Some(Effect::Push),
                    2 => Some(Effect::Pop),
                    3 => Some(Effect::PushClear),
                    // Not an operation the stamp knows: the value and the stack are lost, by name.
                    _ => Some(Effect::Lost(StampRefusal::ContextOp)),
                },
                Kind::RegWrite => Some(Effect::Lost(StampRefusal::RegisterWrite)),
                // The destination is memory: no effect on the register, but the range is kept for the overlap checks.
                // A destination that cannot be read from the packet's words refuses the entry.
                Kind::MemWrite => {
                    self.writes.push(memory_target(form).ok_or(StampRefusal::MemoryWrite)?);
                    None
                }
                // An opcode that was not proven write-free may have written anywhere.
                Kind::Unknown => {
                    blind = true;
                    // A CONTEXT_CONTROL that shadows is named for what it does, any other unproven opcode by the opcode.
                    let shadowing = (form.head[0] >> 8) & 0xff == op::CONTEXT_CONTROL;
                    Some(Effect::Lost(if shadowing { StampRefusal::Shadowing } else { StampRefusal::UnknownOpcode }))
                }
                Kind::Rewind => { blind = true; Some(Effect::Lost(StampRefusal::Rewind)) }
                // A register write of unknown target (or a memory one): the words after it are unknown too.
                Kind::WaitWrite => { blind = true; Some(Effect::Lost(StampRefusal::WaitWrite)) }
                Kind::Draw => { parts.draws.push(form.addr); None }
                Kind::Changed => { blind = true; Some(Effect::Lost(StampRefusal::HeaderChanged)) }
                Kind::Branch | Kind::Indirect => match self.jump(form, depth, parts)? {
                    Ok(step) => {
                        // What the followed words did happens where the packet is.
                        effects.extend(step.effects.into_iter().map(|effect| (form.addr, effect)));
                        seen.extend(step.seen.into_iter().map(|(_, block)| (form.addr, block)));
                        blind = step.blind;
                        if step.chain { ended = Some(form.addr); }
                        None
                    }
                    Err(reason) => { blind = true; Some(Effect::Lost(reason)) }
                },
                Kind::Cond => { conds.push(form); None }
            };
            if blind { blind_at = Some(blind_at.map_or(form.addr, |at| at.min(form.addr))); }
            if let Some(effect) = effect { effects.push((form.addr, effect)); }
            // The words after a chained buffer never run.
            if ended.is_some() { break; }
        }
        // A hook receipt no block accounted for.
        for hook in hooks.iter().filter(|hook| !hook.used && region.contains(&hook.block) && ended.is_none_or(|end| hook.block < end)) {
            effects.push((hook.block, Effect::Unknown(StampRefusal::ReceiptUnfolded)));
        }
        // A conditional region over any effect refuses at the COND_EXEC.
        let mut covered = Vec::new();
        for cond in conds {
            let after = cond.addr + (((cond.head[0] >> 16) & 0x3fff) as u64 + 2) * 4;
            let skipped = after..after + u64::from(cond.aux) * 4;
            if skipped.end > region.end || effects.iter().any(|(at, _)| skipped.contains(at)) {
                // Whether the effects inside run is not known, so none of them is.
                for entry in effects.iter_mut() {
                    if skipped.contains(&entry.0) { entry.1 = Effect::Lost(StampRefusal::Conditional); }
                }
                covered.push((cond.addr, Effect::Lost(StampRefusal::Conditional)));
            }
        }
        effects.extend(covered);
        effects.sort_by_key(|&(at, _)| at);
        // Words after a packet that runs words this fold could not read may have been rewritten by it.
        if let Some(blind_at) = blind_at {
            for entry in effects.iter_mut().filter(|entry| entry.0 > blind_at) { entry.1 = Effect::Lost(StampRefusal::WritesUnknown); }
        }
        Ok(Local { effects, seen, blind: blind_at.is_some(), blind_at })
    }

    /// Runs the buffer or branch target a packet names: its words are read, walked and folded in order, as
    /// the command processor does. `Err` (inner): the words do not say, or the buffer is out of bounds.
    fn jump(&mut self, form: &Form, depth: u32, parts: &mut Parts) -> Result<Result<Step, StampRefusal>, StampRefusal> {
        let started = (depth == 0 && self.count).then(flightrec::now);
        let result = self.jump_inner(form, depth, parts);
        if let Some(started) = started { bump(CHAIN_TICKS, flightrec::now().saturating_sub(started)); }
        result
    }

    fn jump_inner(&mut self, form: &Form, depth: u32, parts: &mut Parts) -> Result<Result<Step, StampRefusal>, StampRefusal> {
        let (target, size, chain) = match jump_of(form) {
            Err(reason) => return Ok(Err(reason)),
            Ok(None) => return Ok(Ok(Step::default())),
            Ok(Some(jump)) => jump,
        };
        if size == 0 { return Ok(Ok(Step { chain, ..Step::default() })); }
        let bytes = u64::from(size) * 4;
        if depth >= MAX_DEPTH { return Ok(Err(StampRefusal::ChainDepth)); }
        if target == 0 || target & 3 != 0 || target.checked_add(bytes).is_none() || bytes > GAP_LIMIT_BYTES { return Ok(Err(StampRefusal::Indirect)); }
        if u64::from(size) > self.words_left { return Ok(Err(StampRefusal::ChainWords)); }
        self.words_left -= u64::from(size);
        let mut words = vec![0u32; size as usize];
        for (i, chunk) in words.chunks_mut(GAP_CHUNK_WORDS).enumerate() {
            match read_words(target + (i * GAP_CHUNK_WORDS) as u64 * 4, chunk, self.map_gen) {
                Ok(()) => {}
                // The mapping moved: the whole entry is read again.
                Err(StampRefusal::Mapping) => return Err(StampRefusal::Mapping),
                Err(_) => return Ok(Err(StampRefusal::Indirect)),
            }
        }
        let (mut forms, mut packets) = (Vec::new(), 0u64);
        if let Err(reason) = walk_gap(target, &words, &mut forms, &mut packets) { return Ok(Err(reason)); }
        let mut sums = Sums::new(target, target + bytes);
        sums.add(target, &words);
        if self.count {
            bump(CHAIN_FOLLOWED, 1);
            bump(CHAIN_WORDS, u64::from(size));
        }
        // The target's own command buffer, when it is one the title built: its hook receipts.
        let mut hooks = TABLE.get().and_then(|table| table.by_base(target).ok()).map(load_hooks).unwrap_or_default();
        let mut child = Parts::default();
        let local = self.region(&forms, &mut hooks, target..target + bytes, depth + 1, &mut child)?;
        child.draws_lost = [child.draws_lost, local.blind_at].into_iter().flatten().min();
        parts.children.push((form.addr, Arc::new(Region::new(target, target + bytes, sums, child))));
        self.reads.push(target..target + bytes);
        Ok(Ok(Step { effects: local.effects.into_iter().map(|(_, effect)| effect).collect(), seen: local.seen, blind: local.blind, chain }))
    }
}

/// `seen` takes a block that was read and holds no clip pair: it changes nothing now and is rechecked
/// at use all the same (the game may turn one of its pairs into a clip write later).
fn load_effect(
    form: &Form, hooks: &mut [HookReceipt], span: &Range<u64>, map_gen: u64, pairs: &mut Vec<(u16, u32)>,
    count: bool, seen: &mut Vec<(u64, Arc<PairBlock>)>,
) -> Option<Effect> {
    let mine: Vec<usize> = (0..hooks.len()).filter(|&i| hooks[i].block == form.addr).collect();
    for &i in &mine { hooks[i].used = true; }
    if form.len < 4 { return Some(Effect::Unknown(StampRefusal::BlockHeader)); }
    let words = [form.head[0], form.head[1], form.head[2], form.head[3]];
    let window = mine.first().map(|&i| hooks[i].data_begin..hooks[i].data_end);
    pairs.clear();
    let block = match indirect::read_block_in(form.addr, words, span.clone(), window, pairs) {
        Ok(block) => block,
        Err(error) => return Some(Effect::Unknown(error.into())),
    };
    if let Some(&i) = mine.first() {
        // The title's pair space: the table is the helper's and its window is unchanged.
        let hook = hooks[i];
        let table = u64::from(words[1]) | u64::from(words[2]) << 32;
        let Some(data) = checked::<32>(hook.data_cb, map_gen) else { return Some(Effect::Unknown(StampRefusal::BlockWindow)); };
        if table != hook.pairs || qword(&data, 0) != hook.data_begin || qword(&data, 8) != hook.data_end
            || table < qword(&data, 24) || table.saturating_add(u64::from(block.count) * 8) > hook.data_end
        {
            return Some(Effect::Unknown(StampRefusal::BlockWindow));
        }
    }
    let mut last = None;
    let mut failure = None;
    for (index, &(register, value)) in pairs.iter().enumerate() {
        if register != CLIP_REGISTER { continue; }
        match mine.iter().find(|&&i| hooks[i].pair as usize == index) {
            Some(&i) if hooks[i].word == value => {
                if count { bump(MATCHED, 1); }
                last = Some(value);
            }
            Some(_) => failure = failure.or(Some(StampRefusal::CachedWordDiffers)),
            None => failure = failure.or(Some(StampRefusal::PairUnreceipted)),
        }
    }
    // A receipt for a pair this table does not hold as a clip write.
    let unfolded = mine.iter().any(|&i| {
        pairs.get(hooks[i].pair as usize).is_none_or(|&(register, _)| register != CLIP_REGISTER)
    });
    if unfolded { failure = failure.or(Some(StampRefusal::ReceiptUnfolded)); }
    match (failure, last) {
        (Some(reason), _) => Some(Effect::Unknown(reason)),
        (None, Some(word)) => Some(Effect::Set(word, Origin::Block(Arc::new(block)))),
        (None, None) => {
            seen.push((form.addr, Arc::new(block)));
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Apply (under the graphics queue lock, in submission order)

struct Resolved {
    start: Val,
    effects: Vec<(u64, Val)>,
    /// Blocks read without a clip pair, by packet address.
    seen: Vec<(u64, Arc<PairBlock>)>,
    /// The entry's words as folded, when it was accepted.
    stream: Option<Arc<Stream>>,
}

/// The writes of an entry that was not folded join the write set, or the set becomes unknown. Whether the
/// entry may have started draws or dispatches (its shaders may store) is returned.
fn keep_shadow(fold: &mut Fold, shadow: Option<&Shadow>) -> bool {
    match shadow {
        Some(Shadow::Known(writes, draws)) => {
            for write in writes { fold.writes.add(write); }
            *draws
        }
        Some(Shadow::Unknown) => { fold.unknown = true; true }
        None => true,
    }
}

/// A compute queue's submission: its writes, in the order its queue's lock gave. It touches neither the
/// clip state nor the sequence the graphics queue's submissions follow. Its dispatches are not listed in any
/// trail: they block every lookup until the queue's submission is proven complete.
fn fold_compute(fold: &mut Fold, prepared: &Prepared, sequence: u64) {
    for entry in &prepared.entries {
        // An entry that writes memory without a dispatch is listed too: the label wait that orders the compute
        // queue before a graphics draw orders its command-processor writes as well.
        let writes = matches!(&entry.shadow, Some(Shadow::Known(writes, _)) if writes.iter().any(|write| write.start < write.end));
        if keep_shadow(fold, entry.shadow.as_ref()) || writes { fold.note_unlisted(prepared.queue, sequence); }
    }
}

enum Admission { Skipped, Compute, Graphics }

/// Classifies a submission for `apply`. Compute submissions in the live window keep their writes here.
/// A submission prepared before the arm ran work this window never saw, so it is listed as unlisted.
fn admit(fold: &mut Fold, sequence: u64, prepared: &Prepared) -> Admission {
    let now = EPOCH.load(Relaxed);
    if now == 0 { return Admission::Skipped; }
    if prepared.epoch != now {
        fold.note_unlisted(prepared.queue, sequence);
        return Admission::Skipped;
    }
    if prepared.compute {
        fold_compute(fold, prepared, sequence);
        return Admission::Compute;
    }
    Admission::Graphics
}

fn fold_entries(fold: &mut Fold, sequence: u64, prepared: &Prepared) -> Vec<Resolved> {
    if !ue::active(prepared.epoch) { return Vec::new(); }
    if let Some(last) = fold.last && last.checked_add(1) != Some(sequence) {
        fold.lose(StampRefusal::SequenceGap);
        // The submissions in between were enqueued and never applied (replay's `enqueue` does that): their draws
        // are listed nowhere, so the newest of them is unlisted until the source proves it complete.
        fold.note_unlisted(crate::gpu::GFX, sequence.saturating_sub(1));
    }
    fold.last = Some(sequence);
    let map_now = MAP_GEN.load(Acquire);
    prepared.entries.iter().enumerate().map(|(index, entry)| {
        fold.ordinal += 1;
        let ordinal = fold.ordinal;
        let done = match &entry.outcome {
            Ok(done) => {
                // The entry's packets run whatever was proven about it: its writes count from here, its own reads included.
                for write in &done.writes { fold.writes.add(write); }
                // Read before an earlier writer of unknown reach ran, or not: no later read is provable.
                let unknown_before = fold.unknown;
                if done.blind { fold.unknown = true; }
                if entry.map_gen != map_now {
                    fold.lose(StampRefusal::Mapping);
                    None
                } else if let Some(reason) = prepared.ue.borrow().refusal(index as u32) {
                    // UE's record checks refused the entry SW folded: it is refused by UE's name, like any
                    // refusal here, so no walk of it carries a value.
                    fold.lose(reason);
                    None
                } else if unknown_before {
                    fold.lose(StampRefusal::WritesUnknown);
                    None
                } else if done.reads.iter().any(|read| fold.writes.hits(read)) {
                    // A write (this entry, this or an earlier submission) into what this entry read: the entry may
                    // have been read before that write ran.
                    fold.lose(StampRefusal::MemoryWrite);
                    None
                } else {
                    bump(MEM_WRITES, done.writes.len() as u64);
                    Some(done)
                }
            }
            Err(reason) => {
                // The refused entry still runs: its writes count from here, or are unknown.
                // A record-less entry of a sealed construction whose writes were walked is no unproved write: only
                // a shadow that could not be walked (Unknown) poisons the epoch.
                let walked = entry.record_missing && matches!(entry.shadow, Some(Shadow::Known(..)));
                if *reason == StampRefusal::UnmappedEntry && prepared.sw.is_some() && !walked {
                    ue::record_unproved_writes(prepared.epoch);
                }
                let shadow = if *reason == StampRefusal::UnmappedEntry && prepared.sw.is_none() {
                    // The legacy caller has no execution-content lease for this scan.
                    ue::unmapped_shadow(prepared.epoch)
                } else { entry.shadow.as_ref() };
                if keep_shadow(fold, shadow) { fold.note_unlisted(crate::gpu::GFX, sequence); }
                fold.lose(*reason);
                None
            }
        };
        let start = fold.val.clone();
        let Some(done) = done else {
            // A value lost here has no origin to reach back to, and the entries before it are no longer linked:
            // their draws, and this entry's own, are listed nowhere.
            if let Ok(dropped) = &entry.outcome && dropped.region.any_draws { fold.note_unlisted(crate::gpu::GFX, sequence); }
            if let Some(tail) = fold.tail.take() && tail.draws_any { fold.note_unlisted(crate::gpu::GFX, tail.sequence); }
            return Resolved { start, effects: Vec::new(), seen: Vec::new(), stream: None };
        };
        let prev = fold.tail.take();
        // The trail is bounded: an entry past it is no longer linked.
        if let Some(prev) = &prev && prev.depth + 1 >= TRAIL && prev.draws_any { fold.note_unlisted(crate::gpu::GFX, prev.sequence); }
        let stream = Arc::new(Stream::new(Arc::clone(&done.region), ordinal, prev, sequence, index as u32, fold.unlisted.clone()));
        fold.tail = Some(Arc::clone(&stream));
        let effects = done.effects.iter().map(|(at, effect)| {
            fold.apply(effect, ordinal);
            (*at, fold.val.clone())
        }).collect();
        Resolved { start, effects, seen: done.seen.clone(), stream: Some(stream) }
    }).collect()
}

fn blocks_of<'a>(values: impl Iterator<Item = &'a Val>) -> Vec<Arc<PairBlock>> {
    let mut blocks: Vec<Arc<PairBlock>> = Vec::new();
    for value in values {
        if let Val::Word(_, Origin::Block(block), _) = value && !blocks.iter().any(|known| Arc::ptr_eq(known, block)) {
            blocks.push(Arc::clone(block));
        }
    }
    blocks
}

/// The guest words the values of a walk rest on: each SET packet's value word that a value of the
/// walk (the one it starts with included, a popped one too) came from, with the word it held and the
/// ordinal of the entry that wrote it.
fn governing_words<'a>(values: impl Iterator<Item = &'a Val>) -> Vec<(u64, u32, u64)> {
    let mut words: Vec<(u64, u32, u64)> = values.filter_map(|value| match value {
        Val::Word(word, Origin::Packet(at), ordinal) => Some((*at, *word, *ordinal)),
        _ => None,
    }).collect();
    words.sort_unstable();
    words.dedup();
    words
}

fn walk_stamp(resolved: &Resolved, span: &Range<u64>, facts: Option<reach::Pinned>) -> WalkStamp {
    let first = resolved.effects.partition_point(|&(at, _)| at < span.start);
    let last = resolved.effects.partition_point(|&(at, _)| at < span.end);
    let start = if first == 0 { resolved.start.clone() } else { resolved.effects[first - 1].1.clone() };
    let effects: Vec<(u64, Val)> = resolved.effects[first..last].to_vec();
    let mut blocks = blocks_of(std::iter::once(&start).chain(effects.iter().map(|(_, value)| value)));
    // Every block the fold read inside the walk is rechecked, clip pair or not.
    blocks.extend(resolved.seen.iter().filter(|(at, _)| span.contains(at)).map(|(_, block)| Arc::clone(block)));
    let values = || std::iter::once(&start).chain(effects.iter().map(|(_, value)| value));
    let words = governing_words(values());
    // The oldest entry a value of the walk was written by: its stretch is the farthest the walk reaches back.
    let oldest = values().filter_map(|value| match value { Val::Word(_, _, ordinal) => Some(*ordinal), _ => None }).min();
    let own = resolved.stream.as_ref().map_or(0, |stream| stream.ordinal);
    let (early, inside): (Vec<_>, Vec<_>) = words.into_iter().map(|(at, word, ordinal)| (at, word, ordinal)).partition(|&(_, _, ordinal)| ordinal < own);
    WalkStamp {
        start, effects: effects.into_boxed_slice(), blocks: blocks.into_boxed_slice(),
        early: early.into_iter().map(|(at, word, _)| (at, word)).collect(), inside: inside.into_iter().map(|(at, word, _)| (at, word)).collect(),
        stream: resolved.stream.clone(), span: span.clone(), facts, oldest,
        early_done: AtomicBool::new(false), inside_done: AtomicU32::new(0), ue: None,
    }
}

/// Folds one accepted submission and hands each sealed walk its stamp.
pub(in crate::gpu) fn apply(sequence: u64, prepared: &Prepared, batch: &crate::gpu::native_pass::packet::Batch) {
    apply_walks(sequence, prepared, &|each| batch.for_each_walk(each));
}

/// `apply` over any list of sealed walks (the batch's, or a test's).
pub(in crate::gpu) fn apply_walks(sequence: u64, prepared: &Prepared, walks: Walks) {
    // Stamp off: one relaxed load. (A submission prepared with it off but applied with it on is `admit`'s.)
    let epoch = EPOCH.load(Acquire);
    if epoch == 0 { return; }
    // The graphics queue's tail, before any refusal below: every armed graphics submission is the entry the queue
    // ran last, whether or not it is folded (`ue::serial`). `tail` is the one before this submission.
    let tail = ue::serial::note(epoch, sequence, prepared);
    // The first use of each construction is the first entry the queue applies over it, whoever won the claim.
    if prepared.epoch == epoch {
        for (ordinal, entry) in prepared.entries.iter().enumerate() {
            if let Some(claim) = &entry.claim { claim.note(epoch, sequence, prepared.queue, ordinal as u32, entry.map_gen, tail); }
        }
    }
    if !sw::legacy() && prepared.epoch != epoch {
        sw::unknown_writes(epoch);
        return;
    }
    if let Some((budget, suffix)) = prepared.sw {
        sw::apply_bounded(sequence, prepared, walks, budget, suffix, tail);
        return;
    }
    if !sw::legacy() {
        sw::unknown_writes(EPOCH.load(Acquire));
        return;
    }
    let lock_start = flightrec::now();
    let mut fold = FOLD.lock();
    match admit(&mut fold, sequence, prepared) {
        Admission::Skipped => return,
        Admission::Compute => {
            COMPUTE_APPLY_TICKS.fetch_add(flightrec::now().saturating_sub(lock_start), Relaxed);
            return;
        }
        Admission::Graphics => {}
    }
    let fold_start = flightrec::now();
    let resolved = fold_entries(&mut fold, sequence, prepared);
    drop(fold);
    bump(APPLY_TICKS, flightrec::now().saturating_sub(fold_start));
    bump(APPLIED, 1);
    let facts = reach::pin();
    walks(&mut |ordinal, span, cell| {
        if let Some(resolved) = resolved.get(ordinal as usize) {
            let stamp = walk_stamp(resolved, &span, facts.clone());
            let _ = cell.publish(ordinal, stamp, &mut || true);
        }
    });
    bump(LOCK_TICKS, flightrec::now().saturating_sub(lock_start));
}

#[cfg(test)]
fn apply_entries(sequence: u64, prepared: &Prepared) -> Vec<Resolved> {
    let mut fold = FOLD.lock();
    if !matches!(admit(&mut fold, sequence, prepared), Admission::Graphics) { return Vec::new(); }
    fold_entries(&mut fold, sequence, prepared)
}

// ---------------------------------------------------------------------------
// Lookup

pub(in crate::gpu) struct WalkStamp {
    start: Val,
    effects: Box<[(u64, Val)]>,
    blocks: Box<[Arc<PairBlock>]>,
    /// The SET words the values rest on (a 0x9F pair is in `blocks`), with what they held: those an earlier
    /// entry wrote, and those of this entry's own words, by address.
    early: Box<[(u64, u32)]>,
    inside: Box<[(u64, u32)]>,
    stream: Option<Arc<Stream>>,
    span: Range<u64>,
    facts: Option<reach::Pinned>,
    /// The oldest entry a value of the walk was written by.
    oldest: Option<u64>,
    early_done: AtomicBool,
    /// How many of `inside` the draws so far have passed.
    inside_done: AtomicU32,
    /// UE's bind of this entry: every use asks UE again (`ue::submit::Bound`). Absent where UE did not run.
    ue: Option<ue::submit::Bound>,
}

impl WalkStamp {
    /// A use of this walk: UE's checks, when UE bound the entry. `draw`: the draw's packet address.
    fn ue_use(&self, draw: Option<u64>, stage: ue::Use) -> Result<(), StampRefusal> {
        match &self.ue {
            Some(bound) => bound.check(draw, stage),
            None => Ok(()),
        }
    }

    /// SW publishes a lease-backed region only after matching UE's ordered predecessor.
    /// Call after validating the lease and clearing the draw's wait veto.
    fn passed_gates(&self, draw: u64) -> sw::GatePasses {
        let bound = self.span.contains(&draw) && self.stream.as_ref()
            .and_then(|stream| stream.region.sw.as_ref()).is_some_and(sw::RegionProof::has_binding);
        sw::GatePasses { sw: bound, ue: bound, pw: true }
    }

    /// The canonical keys of the draws in this walk's span, in the order used by `visit_draws`.
    /// The visitor gets a zero-based member index and `None` where the execution cannot be named.
    /// Returns false if the visitor stopped.
    pub(in crate::gpu) fn walk_draw_keys(&self, f: &mut dyn FnMut(u32, Option<reach::DrawKey>) -> bool) -> bool {
        self.visit_draw_keys(&mut || true, f)
    }

    fn visit_draw_keys(&self, charge: &mut dyn FnMut() -> bool, f: &mut dyn FnMut(u32, Option<reach::DrawKey>) -> bool) -> bool {
        let Some(stream) = &self.stream else { return f(0, None); };
        let mut member = 0;
        stream.region.visit_walk_draws(&self.span, Some(stream.site()), charge, &mut |key| {
            let keep_going = f(member, key);
            member += 1;
            keep_going
        })
    }

    fn value_at(&self, draw: u64) -> &Val {
        let seen = self.effects.partition_point(|&(at, _)| at < draw);
        if seen == 0 { &self.start } else { &self.effects[seen - 1].1 }
    }
}

const UNCHECKED: u8 = 0;
const CHECKED_OK: u8 = 1;
/// A failed recheck: this plus the refusal's index. It sticks.
const FAILED: u8 = 2;

/// A guest dword now, at the current mapping generation (read again if the mapping moved).
fn read_now(at: u64) -> Option<u32> {
    for attempt in 0..RETRIES {
        let mut bytes = [0u8; 4];
        match copy_checked_walk(at, &mut bytes, MAP_GEN.load(Acquire)) {
            Ok(()) => return Some(u32::from_le_bytes(bytes)),
            Err(GuestCopyError::Generation) if attempt + 1 != RETRIES => continue,
            Err(_) => return None,
        }
    }
    None
}

/// Whether the draws and dispatches ordered before `draw` in `stream` are proven not to write anything `ranges` names,
/// over the pinned facts (`WalkStamp::reach`, and the bind-time credit, which has no walk of the fold's). Ok(true) is a
/// deferral (`last` false only, the owner's precheck: a key's facts are pending): never proven, only the final
/// lookup (`last`, which asks `fill`) gives Ok(false).
fn reach_over(
    stream: &Stream, facts: Option<&reach::Pinned>, draw: u64, ranges: &dyn Fn() -> Vec<Range<u64>>, last: bool,
) -> Result<bool, StampRefusal> {
    let start = flightrec::now();
    let current = || facts.is_none_or(reach::Pinned::is_current);
    let verdict = if current() {
        reach::shader_writes_reach(facts, &|visit| stream.visit_earlier(draw, facts, last, visit), ranges, last)
    } else {
        reach::Reach::Unknown
    };
    if last { bump(REACH_TICKS, flightrec::now().saturating_sub(start)); }
    match verdict {
        reach::Reach::ProvenNone if current() => Ok(false),
        reach::Reach::Deferred if !last && current() => Ok(true),
        reach::Reach::BindingRangeUnproven if current() => Err(StampRefusal::BindingRangeUnproven),
        _ => Err(StampRefusal::ShaderWriteUnknown),
    }
}

impl WalkStamp {
    /// Whether the draws and dispatches ordered before the draw at `draw` are proven not to write anything this
    /// walk's recheck reads (reach.rs). A walk with no stream has no draw list: refused.
    fn reach<const COUNTED: bool>(&self, draw: u64) -> Result<(), StampRefusal> {
        if COUNTED { bump(WALK_REACH_LOOKUPS, 1); }
        let Some(stream) = &self.stream else { return Err(StampRefusal::ShaderWriteUnknown); };
        if COUNTED { bump(SHADER_WRITE_CHECK_LOOKUPS, 1); }
        reach_over(stream, self.facts.as_ref(), draw, &|| self.reach_ranges(stream), true).map(|_| ())
    }

    /// Every range of guest memory the recheck of a lookup reads: the SET words the values rest on, the 0x9F
    /// blocks (tables), the entry's words and buffers and those of the entries from the oldest origin on.
    fn reach_ranges(&self, stream: &Stream) -> Vec<Range<u64>> {
        let mut ranges: Vec<Range<u64>> = self.early.iter().chain(self.inside.iter()).map(|&(at, _)| at..at + 4).collect();
        ranges.extend(self.blocks.iter().filter(|block| block.count != 0)
            .map(|block| block.table..block.table.saturating_add(u64::from(block.count) * 8)));
        stream.region.collect_ranges(&mut ranges);
        if let Some(oldest) = self.oldest {
            let mut node = stream.prev.as_ref();
            while let Some(entry) = node.filter(|entry| entry.ordinal >= oldest) {
                entry.region.collect_ranges(&mut ranges);
                node = entry.prev.as_ref();
            }
        }
        ranges
    }

    /// Reads again everything the walk's values rest on: every pair block (clip pair or not) and every
    /// SET word a value came from, whole walk at once. A use that does not follow the stream (the first-use
    /// call of the packet module, `native_ok`) takes this; the draws take `reread`.
    fn verify(&self) -> Result<(), StampRefusal> {
        if !self.blocks.iter().all(|block| indirect::recheck(block).is_ok()) { return Err(StampRefusal::PairChangedAtUse); }
        bump(GOVERNING_WORDS, (self.early.len() + self.inside.len()) as u64);
        if self.early.iter().chain(self.inside.iter()).all(|&(at, word)| read_now(at) == Some(word)) { Ok(()) } else { Err(StampRefusal::GoverningChanged) }
    }

    /// Every word the walk's values rest on, from the oldest origin to the end of the walk, read now and
    /// in full: the frontiers are not used and do not move.
    fn fresh(&self) -> Result<(), StampRefusal> {
        let Some(stream) = &self.stream else { return Ok(()); };
        let mut reads = Reads::default();
        if let Some(oldest) = self.oldest && oldest < stream.ordinal { stream.stretch(oldest, Reread::Fresh, &mut reads)?; }
        stream.region.verify(u64::MAX, Reread::Fresh, &mut reads)?;
        Ok(())
    }

    /// The recheck of one draw: everything in stream order between the last draw that was checked (the cursor,
    /// shared by the walks of the entry) and this one is read again. The walk's own words (every packet,
    /// the SET and 0x9F ones and the clip-free ones between), the governing words, each 0x9F table and each
    /// indirect buffer run before the draw; and, when the draw's value was written by an earlier entry, the
    /// stretch from that origin to this walk. A change refuses this draw and every later one of the entry
    /// by name. A lookup off the main command processor (`worker`) may run ahead of the words in front of
    /// it: it reads from the walk's start, and moves no cursor.
    fn reread(&self, ordinal: u64, draw: u64, worker: bool, scored: bool) -> Result<(), StampRefusal> {
        let Some(stream) = &self.stream else { return Ok(()); };
        let failed = stream.failed.load(Acquire);
        if failed != u64::MAX && failed >> 8 <= draw {
            return Err(StampRefusal::from_code((failed & 0xff) as u32).unwrap_or(StampRefusal::StreamChanged));
        }
        let start = flightrec::now();
        let mut reads = Reads::default();
        let result = self.reread_words(stream, ordinal, draw, worker, &mut reads);
        if scored {
            bump(DRAW_LOOKUPS, 1);
            if reads.words != 0 || reads.blocks != 0 {
                bump(DRAW_CHECKS, 1);
                bump(DRAW_WORDS, reads.words);
                bump(DRAW_BLOCKS, reads.blocks);
            }
            bump(DRAW_TICKS, flightrec::now().saturating_sub(start));
        }
        if let Err(reason) = result {
            stream.failed.fetch_min(draw << 8 | (reason as u64 + 1), AcqRel);
        }
        result
    }

    fn reread_words(&self, stream: &Stream, ordinal: u64, draw: u64, worker: bool, reads: &mut Reads) -> Result<(), StampRefusal> {
        // The SET words an earlier entry wrote: that entry ran before this walk did.
        if worker || !self.early_done.load(Acquire) {
            reads.words += self.early.len() as u64;
            if !self.early.iter().all(|&(at, word)| read_now(at) == Some(word)) { return Err(StampRefusal::GoverningChanged); }
            if !worker { self.early_done.store(true, Release); }
        }
        // This entry's own SET words in front of the draw.
        let upto = self.inside.partition_point(|&(at, _)| at < draw);
        let from = if worker { 0 } else { (self.inside_done.load(Acquire) as usize).min(upto) };
        for &(at, word) in &self.inside[from..upto] {
            reads.words += 1;
            if read_now(at) != Some(word) { return Err(StampRefusal::GoverningChanged); }
        }
        if !worker { self.inside_done.fetch_max(upto as u32, Release); }
        let mode = if worker { Reread::From(self.span.start) } else { Reread::Advance };
        if ordinal < stream.ordinal { stream.stretch(ordinal, mode, reads)?; }
        stream.region.verify(draw, mode, reads)?;
        Ok(())
    }
}

/// A sealed walk's stamp. Empty until `apply` fills it.
#[derive(Default)]
pub(in crate::gpu) struct StampCell {
    walk: OnceLock<Box<WalkStamp>>,
    checked: AtomicU8,
}

impl StampCell {
    fn set(&self, stamp: WalkStamp) {
        let _ = self.walk.set(Box::new(stamp));
        #[cfg(test)]
        keyseam::note_cell_set();
    }

    fn publish(&self, ordinal: u32, stamp: WalkStamp, charge_visit: &mut dyn FnMut() -> bool) -> bool {
        let mut exhausted = false;
        if keyseam::armed() {
            stamp.visit_draw_keys(&mut || {
                exhausted = !charge_visit();
                !exhausted
            }, &mut |member, key| keyseam::reserve(ordinal, member, key));
        }
        if exhausted {
            self.set(sw::refusal_walk(stamp.span, StampRefusal::SwSubmitBudget));
        } else {
            self.set(stamp);
        }
        !exhausted
    }

    fn verdict(&self, state: u8) -> Result<(), StampRefusal> {
        match state.checked_sub(FAILED) {
            Some(index) => Err(StampRefusal::from_code(u32::from(index) + 1).unwrap_or(StampRefusal::PairChangedAtUse)),
            None => self.walk.get().map_or(Ok(()), |walk| sw::check_walk(walk)),
        }
    }

    fn fail(&self, reason: StampRefusal) {
        self.checked.store(FAILED + reason as u8, Release);
    }

    fn claim_next_wall(&self, draw: u64) -> bool {
        let Some(region) = self.walk.get().and_then(|walk| walk.stream.as_ref()).map(|stream| &stream.region) else { return false; };
        let Some(proof) = region.sw.as_ref() else { return false; };
        region.draws.binary_search(&draw).is_ok_and(|index| proof.claim_next_wall(index))
    }

    /// The whole-walk recheck of every pair block this walk's stamp rests on or read inside the walk
    /// (clip pair or not) and of every SET word its values came from: the first-use call of the packet
    /// module takes it, once. A changed one refuses the whole walk. It is not what refuses a draw: each draw
    /// reads again what lies between the cursor and itself (`at`), so a write the console orders after the
    /// first draw and before a later table or word of the same walk is seen at the later draw. Safe to call
    /// often; the answer is cached.
    pub(in crate::gpu) fn recheck(&self) -> bool {
        if EPOCH.load(Acquire) == 0 { return self.walk.get().is_none(); }
        self.checked_once().is_ok()
    }

    fn checked_once(&self) -> Result<(), StampRefusal> {
        match self.checked.load(Acquire) {
            state if state >= CHECKED_OK => return self.verdict(state),
            _ => {}
        }
        let Some(walk) = self.walk.get() else { return Ok(()); };
        let start = flightrec::now();
        let result = walk.verify();
        bump(RECHECK_TICKS, flightrec::now().saturating_sub(start));
        match result {
            Ok(()) => { let _ = self.checked.compare_exchange(UNCHECKED, CHECKED_OK, Release, Acquire); }
            Err(reason) => self.fail(reason),
        }
        self.verdict(self.checked.load(Acquire))
    }

    /// The recheck again, whatever was cached, in full and without the cursors: for a use that credits
    /// (the native path takes the answer as proof, so a word or table that changed after a draw must show).
    /// A change sticks.
    pub(in crate::gpu) fn recheck_now(&self) -> Result<(), StampRefusal> {
        if EPOCH.load(Acquire) == 0 { return Err(StampRefusal::Unapplied); }
        let Some(walk) = self.walk.get() else { return Ok(()); };
        let start = flightrec::now();
        let result = walk.verify().and_then(|()| walk.fresh());
        bump(RECHECK_TICKS, flightrec::now().saturating_sub(start));
        if let Err(reason) = result { self.fail(reason); }
        result.and_then(|()| self.verdict(self.checked.load(Acquire)))
    }

    /// Bits 26..27 of PA_CL_CLIP_CNTL at the draw whose packet is at `draw`.
    pub(in crate::gpu) fn at(&self, draw: u64) -> Result<u8, StampRefusal> {
        self.lookup::<false>(draw, false, Past::No)
    }

    fn lookup<const COUNTED: bool>(&self, draw: u64, worker: bool, past: Past) -> Result<u8, StampRefusal> {
        self.lookup_with_gates::<COUNTED>(EPOCH.load(Acquire), draw, worker, past, &mut sw::GatePasses::default())
    }

    fn lookup_with_gates<const COUNTED: bool>(&self, epoch: u64, draw: u64, worker: bool, past: Past,
        gates: &mut sw::GatePasses,
    ) -> Result<u8, StampRefusal> {
        if !sw::live(epoch) { return Err(StampRefusal::Unapplied); }
        let Some(walk) = self.walk.get() else { return Err(StampRefusal::Unapplied); };
        // A recording flag or its inherited queue dependency can veto this draw.
        // The protected pre-issue callback is the only place that can discharge a dependency.
        if let Some(reason) = past.refusal() { return Err(reason); }
        self.verdict(self.checked.load(Acquire))?;
        walk.ue_use(Some(draw), if worker { ue::Use::Worker } else { ue::Use::Main })?;
        if COUNTED { *gates = walk.passed_gates(draw); }
        let value = walk.value_at(draw);
        if let Val::Word(_, _, ordinal) = value { walk.reread(*ordinal, draw, worker, true)?; }
        match value {
            Val::Word(word, _, _) if word & BIT22 != 0 => Err(StampRefusal::Bit22),
            Val::Word(word, _, _) => {
                walk.reach::<COUNTED>(draw)?;
                check_writes_at_use(epoch)?;
                Ok(((word >> 26) & 3) as u8)
            }
            Val::Default => Err(StampRefusal::Default),
            Val::Unknown(reason) => Err(*reason),
        }
    }

    /// `at` for a use that credits, after `recheck_now` read everything fresh: it reads only. The cursors the
    /// draws of the main command processor depend on do not move.
    fn credit_at(&self, draw: u64) -> Result<u8, StampRefusal> {
        let epoch = EPOCH.load(Acquire);
        if epoch == 0 { return Err(StampRefusal::Unapplied); }
        let Some(walk) = self.walk.get() else { return Err(StampRefusal::Unapplied); };
        self.verdict(self.checked.load(Acquire))?;
        // Final credit: every pass the walk rests on must be committed, and none withdrawn, right now.
        sw::check_credit(walk)?;
        walk.ue_use(Some(draw), ue::Use::Credit)?;
        if let Some(stream) = &walk.stream {
            let failed = stream.failed.load(Acquire);
            if failed != u64::MAX && failed >> 8 <= draw {
                return Err(StampRefusal::from_code((failed & 0xff) as u32).unwrap_or(StampRefusal::StreamChanged));
            }
        }
        match walk.value_at(draw) {
            Val::Word(word, _, _) if word & BIT22 != 0 => Err(StampRefusal::Bit22),
            Val::Word(word, _, _) => {
                walk.reach::<false>(draw)?;
                check_writes_at_use(epoch)?;
                Ok(((word >> 26) & 3) as u8)
            }
            Val::Default => Err(StampRefusal::Default),
            Val::Unknown(reason) => Err(*reason),
        }
    }

    /// `at`, counted once for the row. `worker`: the lookup runs on a command processor that is not the main one.
    pub(in crate::gpu) fn at_member_counted(
        &self, draw: u64, worker: bool, past: Past, member: impl FnOnce() -> (bool, Option<u8>),
    ) -> Result<u8, StampRefusal> {
        let epoch = EPOCH.load(Acquire);
        let mut gates = sw::GatePasses::default();
        let result = self.lookup_with_gates::<true>(epoch, draw, worker, past, &mut gates);
        count_draw(epoch, result, gates, member, || self.claim_next_wall(draw));
        result
    }

    /// An absent verdict means this execution began off. Required executions carry a verdict even when unapplied.
    pub(in crate::gpu) fn admits(&self, verdict: Option<Result<u8, StampRefusal>>) -> bool {
        (verdict.is_none() && self.walk.get().is_none()) || self.native_ok(verdict)
    }

    /// The draw must have stamped the assumed bits if a lookup ran. The whole walk still needs the same
    /// bits throughout and no failed recheck of its entry.
    pub(in crate::gpu) fn native_ok(&self, verdict: Option<Result<u8, StampRefusal>>) -> bool {
        if verdict != Some(Ok(NATIVE_BITS)) { return false; }
        let epoch = EPOCH.load(Acquire);
        if check_writes_at_use(epoch).is_err() { return false; }
        let Some(walk) = self.walk.get() else { return false; };
        if walk.ue_use(None, ue::Use::Admission).is_err() { return false; }
        let failed = walk.stream.as_ref().is_some_and(|stream| stream.failed.load(Acquire) >> 8 < walk.span.end);
        !failed && self.recheck() && std::iter::once(&walk.start).chain(walk.effects.iter().map(|(_, value)| value)).all(|value| {
            matches!(value, Val::Word(word, _, _) if word & BIT22 == 0 && ((word >> 26) & 3) as u8 == NATIVE_BITS)
        }) && check_writes_at_use(epoch).is_ok()
    }
}

fn check_writes_at_use(epoch: u64) -> Result<(), StampRefusal> {
    if !sw::live(epoch) { return Err(StampRefusal::Unapplied); }
    if sw::writes_unknown(epoch) || pw::unknown_writes(epoch) { return Err(StampRefusal::WritesUnknown); }
    Ok(())
}

/// The bits every draw of a walk shares, or the reason it has none.
#[allow(dead_code)] // The C3 clip proof takes it once the stamp is credited.
pub(in crate::gpu::native_pass) fn walk_clip(cell: &StampCell, draws: impl Iterator<Item = u64>, past: Past) -> Result<u8, StampRefusal> {
    if let Some(reason) = past.refusal() { return Err(reason); }
    cell.recheck_now()?;
    let mut shared = None;
    for draw in draws {
        let bits = cell.credit_at(draw)?;
        if *shared.get_or_insert(bits) != bits { return Err(StampRefusal::Mixed); }
    }
    shared.ok_or(StampRefusal::Unapplied)
}

// ---------------------------------------------------------------------------
// Row

pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str, view: Option<u32>, epoch: u64, flips: usize) {
    if REPORT_EPOCH.load(Relaxed) != epoch { return; }
    let count = |index: usize| COUNT[index].load(Relaxed);
    let view = view.map_or_else(|| "unavailable".into(), |view| view.to_string());
    let _ = write!(out, "NPASS CLIP_STAMP label={label} view={view} mode=hash stamped={}", count(STAMPED));
    for &reason in &StampRefusal::ALL[..StampRefusal::SwSecondaryClipWrite as usize] {
        let draws = UNSTAMPED[reason as usize].load(Relaxed);
        if reason == StampRefusal::Default {
            let _ = write!(out, " default={draws}");
        } else {
            let _ = write!(out, " unstamped_{}={draws}", reason.label());
        }
    }
    let _ = write!(out, " receipts={} matched={} hle_runs={} clip_stamp_run_rewritten={} verify_words={} memory_writes={} gap_words={} gap_packets={} entries={} entries_refused={} applied={} hooks={} constructs={} audit_entries={} clip_audit_mismatch={} compute_entries={} blind_walked={} blind_unknown={} governing_words={} chains_followed={} chain_words={} draw_lookups={} draw_rechecks={} draw_recheck_words={} draw_recheck_blocks={} shader_reach_lookups={}",
        count(RECEIPT_FORMS), count(MATCHED), count(HLE_RUNS), count(RUNS_REWRITTEN), count(VERIFY_WORDS), count(MEM_WRITES),
        count(GAP_WORDS), count(GAP_PACKETS), count(ENTRIES),
        count(ENTRIES_REFUSED), count(APPLIED), count(HOOKS_SEEN), count(CONSTRUCTS), count(AUDIT_ENTRIES), count(AUDIT_MISMATCH),
        count(COMPUTE_ENTRIES), count(BLIND_ENTRIES), count(BLIND_UNKNOWN), count(GOVERNING_WORDS),
        count(CHAIN_FOLLOWED), count(CHAIN_WORDS), count(DRAW_LOOKUPS), count(DRAW_CHECKS), count(DRAW_WORDS), count(DRAW_BLOCKS),
        count(REACH_LOOKUPS));
    let clock_hz = flightrec::frequency_hz().max(1);
    let hz = clock_hz as f64;
    let prepare = count(PREPARE_TICKS);
    let compute_blind = count(COMPUTE_BLIND_TICKS);
    let gfx_shadow = count(GFX_SHADOW_TICKS);
    // verify is the run-hash re-read on the submitting thread; it is inside prepare. blind is the raw
    // header walk of the refused graphics entries and the compute entries (the refused ones' part is inside prepare).
    // chain is the time to follow indirect buffers and branches inside prepare. draw_recheck is the time of every
    // draw's lookup (all of it on the command processors' threads, none on the submitting thread).
    // The graphics and compute preparation branches are disjoint. Compute apply is timed separately.
    for (name, ticks) in [
        ("prepare", prepare), ("verify", count(VERIFY_TICKS)), ("apply", count(APPLY_TICKS)),
        ("recheck", count(RECHECK_TICKS)), ("lock_hold", count(LOCK_TICKS)), ("audit", count(AUDIT_TICKS)),
        ("blind", gfx_shadow.saturating_add(compute_blind)), ("chain", count(CHAIN_TICKS)),
        ("draw_recheck", count(DRAW_TICKS)), ("shader_reach", count(REACH_TICKS)),
        ("compute_blind", compute_blind), ("gfx_shadow", gfx_shadow),
        ("submit_total", prepare.saturating_add(compute_blind)), ("compute_apply", COMPUTE_APPLY_TICKS.load(Relaxed)),
    ] {
        let micros = ticks as f64 * 1e6 / hz;
        let _ = write!(out, " {name}_us={micros:.1}");
        if flips != 0 { let _ = write!(out, " {name}_us_per_flip={:.3}", micros / flips as f64); }
    }
    let _ = write!(out, " reach_unlisted_queue={} reach_hop_cap={}",
        count(REACH_UNLISTED_QUEUE), count(REACH_HOP_CAP));
    render_why(out, epoch, clock_hz);
    if DIAG.load(Relaxed) {
        let _ = writeln!(out, "NPASS CLIP_STAMP_DIAG label={label} not proven, credits nothing; refused_only_by=shader_write_unknown equal=0 differ=0");
    }
}

fn render_why(out: &mut String, epoch: u64, hz: u64) {
    let _ = write!(out, " walk_reach_lookups={} shader_write_check_lookups={}",
        COUNT[WALK_REACH_LOOKUPS].load(Relaxed), COUNT[SHADER_WRITE_CHECK_LOOKUPS].load(Relaxed));
    for (name, count) in UNMAPPED_NAMES.into_iter().zip(&UNMAPPED) {
        let _ = write!(out, " unmapped_{name}={}", count.load(Relaxed));
    }
    for (producer, roles) in WRITER_PRODUCERS.into_iter().zip(&SHARED_WRITER) {
        for (role, opcodes) in WRITER_ROLES.into_iter().zip(roles) {
            for (opcode, count) in WRITER_OPCODES.into_iter().zip(opcodes) {
                let count = count.load(Relaxed);
                if count != 0 {
                    let _ = write!(out, " shared_writer_{producer}_{role}_{opcode}={count}");
                }
            }
        }
    }
    for (reason, buckets) in StampRefusal::ALL[..StampRefusal::SwSecondaryClipWrite as usize].iter().zip(&LOOKUP_REFUSALS) {
        let counts = buckets.each_ref().map(|count| count.load(Relaxed));
        if counts.iter().all(|&count| count == 0) { continue; }
        for (name, count) in LOOKUP_BUCKETS.into_iter().zip(counts) {
            let _ = write!(out, " lookup_{}_{name}={count}", reason.label());
        }
    }
    sw::append_row(out, epoch, hz);
    let ue_ticks = ue::report_epoch(epoch).map_or(0, |armed| armed.submit_ticks());
    let submit_all = COUNT[PREPARE_TICKS].load(Relaxed).saturating_add(COUNT[COMPUTE_BLIND_TICKS].load(Relaxed)).saturating_add(ue_ticks);
    split::append_row(out, submit_all, hz);
    sw::append_precheck(out);
    out.push('\n');
}

#[cfg(test)]
mod tests;
