//! Vertex stream and original index receipts (arm switch `stream_receipts`).
//!
//! `stream.selection` is class 2. At the root setter call `+ad8e33`, whose
//! callee `+9819d0` the bindings group already filters by return `+ad8e38`,
//! the root word `P = u64[root]` points at 11 descriptors of 16 bytes. The
//! CPU wrote them once at mesh load (TRACE-BINDGAPS G6.3) and nothing writes
//! them again until the setter at `+ac33e0` retires the array. So the bytes
//! read in place at the walk are the reaching version while the array is
//! live. This file reads them, runs the self-checks, and joins the array to
//! its install and retirement seen at `+ac33e0`.
//!
//! The original index rule: the walk binds `S+8` (`S = R15 + RBX`), the mesh's
//! original index descriptor. `renderer+0xde8` is the cull's compacted output
//! and is read here only as an exclusion check, never as a value source.
//!
//! The field stays `awaiting_g6_g7_proof` until the deciding G6 and G7
//! counters of the proof lane print zero violations. `proof.rs` joins its
//! printed checks into one report result (`note_walk_proof`) and marks a
//! window whose live proof rows break a rule (`note_proof_broken`); the
//! result only gates, it never supplies a value. Nothing here reads a
//! command word, a register of the port, or the shader binary store.
//!
//! Row draws (the Spot function's consumer `+ab57d0`) have their own receipt,
//! store and counters, apart from the walk's. Its root call at `+ab586a`
//! reads `P = u64[C+0xb0]`; the draw's guard is the next call after it on the
//! same fiber, so a per-producer record of the latest row root call, taken at
//! the guard and matched on the game's own words, joins the two. The receipt
//! only compares; it never supplies a draw value.
//!
//! Title thread cost, with the switch on: no lock, no wait, no allocation, no
//! file write. The reads go through the checked walk copy. Counters are
//! striped by thread and relaxed. The life table is bounded and static, and a
//! full table drops and counts. With the switch at 0 the only added work on a
//! title thread is one relaxed load.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{
    AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use super::super::game::TraceId;
use super::sites::Fingerprint;
use super::types::{FieldState, Value};
use crate::titlefix::fnv1a;

/// Retirement and install setter of the stream table array, `set+0x58`.
pub(super) const RETIRE_SITE: u64 = 0xac33e0;
/// The inline index bind in the family walk, after the state run is chosen.
pub(super) const BIND_SITE: u64 = 0xad8e6f;
const TABLE_SLOT_OFFSET: u64 = 0x58;

/// The setter body, so the read at `set+0x58` is of the code that was traced.
pub(super) const RETIRE_CALLERS: &[Fingerprint] =
    &[Fingerprint { rva: RETIRE_SITE, len: 0x2e, hash: 0x00b3_6e3f_ac00_5f25 }];
/// The walk's index and root section, which holds the bind and its guard.
pub(super) const BIND_CALLERS: &[Fingerprint] =
    &[Fingerprint { rva: 0xad8e38, len: 143, hash: 0xc03a_0b8e_47a0_8789 }];

const ROOT_CALL: u32 = 0xad8e33;
const RENDERER_GLOBAL: u64 = 0x2f65f58;
const COMPACTED_OFFSET: u64 = 0xde8;
const COMPACTED_BYTES: u64 = 0x700_0000;
const DESCRIPTORS: usize = 11;
const DESCRIPTOR_BYTES: usize = 16;
pub(super) const TABLE_BYTES: usize = DESCRIPTORS * DESCRIPTOR_BYTES;
const POSITION: usize = 1;
const POSITION_ALIAS: usize = 9;
const STATIC_MASK: u32 = 0x14b;
const OPTIONAL_MASK: u32 = 0x290;
const BIT6: u32 = 0x40;
const BIT7: u32 = 0x80;
const BIT9: u32 = 0x200;
const BIT6_SLOTS_MASK: u32 = 0x3f;
const BAKED_OFFSET: u64 = 0x10;
/// The return of the row consumer's root call, folded after the context word.
const ROW_RETURN: u64 = 0xab586f;
/// `C+0xb0`: the table word the row's setter `+9f80a0` stores for the root call.
const OWNER_TABLE_OFFSET: u64 = 0xb0;
const ROW_TABLE_DIFFERS_NEXT: u32 = 0xab5a00;

const NOT_RECEIVED: TraceId = TraceId { reason: "no_stream_receipt", next_rva: ROOT_CALL };
const AWAITING: TraceId = TraceId { reason: "awaiting_g6_g7_proof", next_rva: 0x9f812d };

// ---------------------------------------------------------------- switch

static SWITCH: AtomicU32 = AtomicU32::new(0);

/// The row generation. `set_switch` and `arm` bump it, so a row record written under an earlier run of the
/// switch or an earlier arm can never be taken, even when the epoch tag is unchanged.
static ROW_GEN: AtomicU64 = AtomicU64::new(1);

/// Changes only between windows (the control thread holds the window lock).
pub(in crate::gpu::native_pass) fn set_switch(on: bool) {
    ROW_GEN.fetch_add(1, AcqRel);
    SWITCH.store(u32::from(on), Relaxed);
}

pub(super) fn enabled() -> bool {
    SWITCH.load(Relaxed) != 0
}

/// The two optional sites of this switch start disabled and come on with it.
pub(super) fn wants(rva: u64) -> bool {
    (rva == RETIRE_SITE || rva == BIND_SITE) && enabled()
}

/// The walk's G6 and G7 result, joined from the proof lane's own counters (`WALK_PROOF`): see
/// [`ProofLatch::refusal`].
pub(super) fn g6_g7_proved() -> bool {
    WALK_PROOF.refusal(ProofGate::now()).is_none()
}

/// The same for row draws. It is its own proof: a walk proof never credits rows. See [`row_refusal`].
pub(super) fn g6_g7_rows_proved() -> bool {
    row_refusal().is_none()
}

// ------------------------------------------------------------ G6 and G7 join

/// What one proof report decided for the walk's deciding G6 and G7 checks. `proof.rs` joins the printed
/// checks; this file only keeps the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProofOutcome {
    /// Every deciding check printed `observed` with zero violations, under the mapping it was armed with.
    Proved,
    /// At least one deciding check printed a nonzero violation count.
    Violations,
    /// A deciding check was missing, printed twice, undecided or without population, or the mapping moved.
    Unavailable,
}

impl ProofOutcome {
    const fn code(self) -> u64 {
        match self {
            Self::Proved => 1,
            Self::Violations => 2,
            Self::Unavailable => 3,
        }
    }
}

/// The window a credit is asked in.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProofGate {
    pub(super) tag: u64,
    pub(super) generation: u64,
    pub(super) mapping: u64,
}

impl ProofGate {
    fn now() -> Self {
        Self {
            tag: TAG.load(Acquire),
            generation: ROW_GEN.load(Acquire),
            mapping: crate::mem::MAP_GEN.load(Acquire),
        }
    }
}

/// The latest proof report, behind a sequence word (even is stable), and the proof lane's live marks.
pub(super) struct ProofLatch {
    seq: AtomicU64,
    outcome: AtomicU64,
    epoch: AtomicU64,
    generation: AtomicU64,
    mapping: AtomicU64,
    /// 1 + the mapping generation under which a report printed violations. A later report never clears it.
    violated: AtomicU64,
    /// The epoch the proof lane is armed for.
    armed: AtomicU64,
    /// The epoch whose live proof rows broke a deciding rule or left a hole.
    broken: AtomicU64,
}

impl ProofLatch {
    pub(super) const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            outcome: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            mapping: AtomicU64::new(0),
            violated: AtomicU64::new(0),
            armed: AtomicU64::new(0),
            broken: AtomicU64::new(0),
        }
    }

    /// One report of `epoch`. `generation` is the row generation when it is noted, `mapping` the mapping
    /// generation its window was armed and joined under. The latest report replaces the earlier one.
    pub(super) fn note(&self, epoch: u64, outcome: ProofOutcome, generation: u64, mapping: u64) {
        if outcome == ProofOutcome::Violations {
            self.violated.store(mapping.wrapping_add(1), Release);
        }
        loop {
            let seq = self.seq.load(Acquire);
            if seq & 1 == 0 && self.seq.compare_exchange(seq, seq + 1, AcqRel, Relaxed).is_ok() {
                std::sync::atomic::fence(Release);
                self.outcome.store(outcome.code(), Relaxed);
                self.epoch.store(epoch, Relaxed);
                self.generation.store(generation, Relaxed);
                self.mapping.store(mapping, Relaxed);
                self.seq.store(seq + 2, Release);
                return;
            }
            std::hint::spin_loop();
        }
    }

    pub(super) fn arm(&self, epoch: u64) {
        self.armed.store(epoch, Release);
    }

    pub(super) fn breaks(&self, epoch: u64) {
        if epoch != 0 {
            self.broken.store(epoch, Release);
        }
    }

    /// Whether `epoch`'s own live proof rows broke a deciding rule or left a hole (the latest mark only).
    pub(super) fn broke(&self, epoch: u64) -> bool {
        epoch != 0 && self.broken.load(Acquire) == epoch
    }

    fn snapshot(&self) -> Option<[u64; 4]> {
        let before = self.seq.load(Acquire);
        if before & 1 != 0 {
            return None;
        }
        let words = [&self.outcome, &self.epoch, &self.generation, &self.mapping].map(|cell| cell.load(Relaxed));
        std::sync::atomic::fence(Acquire);
        (self.seq.load(Relaxed) == before).then_some(words)
    }

    /// `None` only when all hold: the latest report proved every deciding check under the mapping of now; no
    /// report under this mapping printed violations; it came from an earlier window and a later arm; the proof
    /// lane is armed for this window; and none of this window's live proof rows broke a rule or left a hole.
    /// The report never lends a value: the receipt keeps its own read, lifetime and checks.
    pub(super) fn refusal(&self, gate: ProofGate) -> Option<&'static str> {
        let Some([outcome, epoch, generation, mapping]) = self.snapshot() else { return Some("proof_report_torn") };
        if outcome == 0 {
            return Some("proof_report_unseen");
        }
        if self.violated.load(Acquire) == gate.mapping.wrapping_add(1) {
            return Some("proof_violations_under_mapping");
        }
        if outcome == ProofOutcome::Violations.code() {
            return Some("proof_report_violations");
        }
        if outcome != ProofOutcome::Proved.code() {
            return Some("proof_report_unavailable");
        }
        if mapping != gate.mapping {
            return Some("proof_mapping_changed");
        }
        if gate.tag == 0 || gate.tag == epoch || gate.generation <= generation {
            return Some("proof_window_not_earlier");
        }
        if self.armed.load(Acquire) != gate.tag {
            return Some("proof_lane_unarmed");
        }
        if self.broken.load(Acquire) == gate.tag {
            return Some("proof_live_violation_or_hole");
        }
        None
    }
}

static WALK_PROOF: ProofLatch = ProofLatch::new();

/// The proof lane's report of `epoch` for the walk. `mapping` is the generation the window was armed and
/// joined under; the row generation of now marks which arms come after it.
pub(super) fn note_walk_proof(epoch: u64, outcome: ProofOutcome, mapping: u64) {
    WALK_PROOF.note(epoch, outcome, ROW_GEN.load(Acquire), mapping);
}

/// The proof lane armed for `epoch` (0 when it stops).
pub(super) fn note_proof_armed(epoch: u64) {
    WALK_PROOF.arm(epoch);
}

/// A live proof row of `epoch` broke a deciding rule, failed its reads or was dropped.
pub(super) fn note_proof_broken(epoch: u64) {
    WALK_PROOF.breaks(epoch);
}

/// The report join's check that its own window had no live break, even one outside its scored ticks.
pub(super) fn proof_broken(epoch: u64) -> bool {
    WALK_PROOF.broke(epoch)
}

/// The row proof: G6r-1 clean in the row counters, then G7r. G7r needs the row draw's own index bind
/// against its table's slot 0 and the compacted range; no hook observes that bind, so G7r has no population
/// and rows stay unproved under that name.
fn row_refusal() -> Option<&'static str> {
    match g6r1_state() {
        "clean" => Some("g7r_row_index_bind_unobserved"),
        "violations" => Some("g6r1_violations"),
        _ => Some("g6r1_undecided"),
    }
}

// ------------------------------------------------------------ descriptors

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Descriptor {
    pub(super) base: u64,
    pub(super) stride: u16,
    pub(super) count: u32,
    pub(super) format: u32,
}

impl Descriptor {
    /// Word layout of the title's buffer descriptor: base low, base high in
    /// the low half of word 1, stride in bits 16 to 29 of word 1, count in
    /// word 2, format word 3.
    pub(super) fn decode(raw: &[u8]) -> Self {
        let word = |at: usize| u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
        let high = u64::from(u16::from_le_bytes([raw[4], raw[5]]));
        Self {
            base: u64::from(word(0)) | (high << 32),
            stride: ((word(4) >> 16) & 0x3fff) as u16,
            count: word(8),
            format: word(12),
        }
    }

    /// Bytes an index range covers. An unknown stride counts as four.
    fn index_bytes(self) -> u64 {
        let width = if self.stride == 2 { 2 } else { 4 };
        u64::from(self.count) * width
    }
}

// ---------------------------------------------------------------- lifetime

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Life {
    pub(super) born: u64,
    pub(super) died: u64,
}

struct LifeSlot {
    key: AtomicU64,
    born: AtomicU64,
    died: AtomicU64,
}

impl LifeSlot {
    const fn new() -> Self {
        Self { key: AtomicU64::new(0), born: AtomicU64::new(0), died: AtomicU64::new(0) }
    }
}

const PROBES: usize = 8;
/// Attempts at one consistent (born, died) pair before the read counts as retired.
const LOOKUP_TRIES: usize = 8;
/// A lifetime that could not be read consistently: a birth no receipt can carry, a death that nothing precedes.
const TORN: Life = Life { born: u64::MAX, died: u64::MAX };

/// A bounded table of table-array lifetimes keyed by address. An install
/// stamps a new birth sequence and clears the death. A retirement stamps the
/// death. So a reused address gets a new birth and no old receipt matches it.
pub(super) struct Lives<const N: usize> {
    seq: AtomicU64,
    slots: [LifeSlot; N],
}

impl<const N: usize> Lives<N> {
    pub(super) const fn new() -> Self {
        Self { seq: AtomicU64::new(0), slots: [const { LifeSlot::new() }; N] }
    }

    fn find(&self, key: u64, claim: bool) -> Option<&LifeSlot> {
        let start = (((key >> 3).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 40) as usize % N;
        for step in 0..PROBES.min(N) {
            let slot = &self.slots[(start + step) % N];
            let seen = slot.key.load(Relaxed);
            if seen == key {
                return Some(slot);
            }
            if seen == 0 && claim {
                match slot.key.compare_exchange(0, key, AcqRel, Relaxed) {
                    Ok(_) => return Some(slot),
                    Err(now) if now == key => return Some(slot),
                    Err(_) => {}
                }
            } else if seen == 0 {
                return None;
            }
        }
        None
    }

    /// False when the table is full for this key. The caller counts the drop.
    pub(super) fn install(&self, key: u64) -> bool {
        self.install_with(key, || {})
    }

    /// `between` runs between the two stores of a birth.
    fn install_with(&self, key: u64, between: impl FnOnce()) -> bool {
        let Some(slot) = (key != 0).then(|| self.find(key, true)).flatten() else { return false };
        let seq = self.seq.fetch_add(1, Relaxed) + 1;
        // The birth first, then the clear of the death: a reader between the two stores sees the new birth
        // with the old death, which looks retired, never the old birth looking live.
        slot.born.store(seq, Release);
        between();
        slot.died.store(0, Release);
        true
    }

    pub(super) fn retire(&self, key: u64) -> bool {
        let Some(slot) = (key != 0).then(|| self.find(key, true)).flatten() else { return false };
        let seq = self.seq.fetch_add(1, Relaxed) + 1;
        slot.died.store(seq, Release);
        true
    }

    pub(super) fn lookup(&self, key: u64) -> Option<Life> {
        self.lookup_with(key, || {})
    }

    /// `between` runs after the first read of the birth of each attempt. A pair is returned only when both
    /// reads of the birth agree. Only an absent key is `None`: a read that does not settle within the bound
    /// is a retired birth (`TORN`), which every check refuses.
    fn lookup_with(&self, key: u64, mut between: impl FnMut()) -> Option<Life> {
        let slot = (key != 0).then(|| self.find(key, false)).flatten()?;
        for _ in 0..LOOKUP_TRIES {
            let born = slot.born.load(Acquire);
            between();
            let died = slot.died.load(Acquire);
            if slot.born.load(Acquire) == born {
                return Some(Life { born, died });
            }
            std::hint::spin_loop();
        }
        Some(TORN)
    }

    pub(super) fn now(&self) -> u64 {
        self.seq.load(Acquire)
    }
}

pub(super) static LIVES: Lives<4096> = Lives::new();

/// A receipt is stale when its array was born again or died before the read.
fn stale(receipt: &Receipt, life: Option<Life>) -> bool {
    let Life { born, died } = life.unwrap_or_default();
    born != receipt.born || (died != 0 && died <= receipt.seq)
}

// ----------------------------------------------------------------- receipt

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    Valid,
    Unreadable,
    NullTable,
    OtherShape,
    Bit6Unreadable,
    AliasMismatch,
    CompactedUnchecked,
    Compacted,
    Stale,
    Slot0Differs,
    /// Rows only: `u64[C+0xb0]` is not the root word `P`.
    RowTableDiffers,
}

/// Every verdict, in the order its code is stored in a row record.
const VERDICTS: [Verdict; 11] = [
    Verdict::Valid,
    Verdict::Unreadable,
    Verdict::NullTable,
    Verdict::OtherShape,
    Verdict::Bit6Unreadable,
    Verdict::AliasMismatch,
    Verdict::CompactedUnchecked,
    Verdict::Compacted,
    Verdict::Stale,
    Verdict::Slot0Differs,
    Verdict::RowTableDiffers,
];

impl Verdict {
    /// 1 + the index, so an empty word is no verdict.
    fn code(self) -> u64 {
        VERDICTS.iter().position(|verdict| *verdict == self).map_or(0, |at| at as u64 + 1)
    }

    /// An unknown or empty code is `Unreadable`, which no check credits.
    fn from_code(code: u64) -> Self {
        code.checked_sub(1).and_then(|at| VERDICTS.get(at as usize)).copied().unwrap_or(Verdict::Unreadable)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bind {
    pub(super) base: u64,
    pub(super) count: u32,
    pub(super) compacted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Receipt {
    pub(super) table: u64,
    pub(super) digest: u64,
    pub(super) index: Descriptor,
    pub(super) position: Descriptor,
    pub(super) vertices: Option<u32>,
    pub(super) slot0_equal: Option<bool>,
    pub(super) optional_bits: u32,
    pub(super) born: u64,
    pub(super) seq: u64,
    pub(super) verdict: Verdict,
    pub(super) bind: Option<Bind>,
}

// ---------------------------------------------------------- kept tables

/// Copies of the table kept. It moves only when the receipt is armed.
static KEPT_COPIES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) fn kept_copies() -> u64 {
    KEPT_COPIES.load(Relaxed)
}

const KEPT_WORDS: usize = TABLE_BYTES / 8;
const KEPT_PROBES: usize = 4;

/// One kept copy, behind a sequence word: even is stable, odd is being written.
struct KeptSlot {
    seq: AtomicU64,
    table: AtomicU64,
    born: AtomicU64,
    digest: AtomicU64,
    /// Length of the copy in bytes in the low 32 bits, bit 32 = stable across the copy.
    meta: AtomicU64,
    words: [AtomicU64; KEPT_WORDS],
}

impl KeptSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            table: AtomicU64::new(0),
            born: AtomicU64::new(0),
            digest: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            words: [const { AtomicU64::new(0) }; KEPT_WORDS],
        }
    }
}

/// A copy of one table array's 176 bytes as the game wrote them, in a static bounded store keyed by (table
/// address, birth). The receipt itself is not widened: its size is part of the reserved pool. Nothing here
/// allocates, locks or waits. A writer that finds a slot busy drops its copy, and a reader that sees a slot
/// change gets nothing, so a lost or replaced copy refuses as unread.
pub(super) struct Kept<const N: usize> {
    slots: [KeptSlot; N],
}

pub(super) struct KeptCopy {
    pub(super) bytes: [u8; TABLE_BYTES],
    pub(super) len: u32,
    pub(super) stable: bool,
}

impl<const N: usize> Kept<N> {
    pub(super) const fn new() -> Self {
        Self { slots: [const { KeptSlot::new() }; N] }
    }

    fn start(table: u64) -> usize {
        (((table >> 3).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 40) as usize % N
    }

    /// The copy of `bytes` (its length is recorded as given, at most 176 are stored), bound to the receipt's
    /// digest. A copy already held under the same (table, birth, digest) keeps an unstable mark. False when
    /// dropped.
    pub(super) fn put(&self, table: u64, born: u64, digest: u64, stable: bool, bytes: &[u8]) -> bool {
        self.put_mode(table, born, digest, stable, bytes, false)
    }

    /// Row copies: a re-put of a held (table, birth, digest) whose bytes differ marks the slot unstable and
    /// keeps the old bytes. It never overwrites a held copy.
    pub(super) fn put_strict(&self, table: u64, born: u64, digest: u64, stable: bool, bytes: &[u8]) -> bool {
        self.put_mode(table, born, digest, stable, bytes, true)
    }

    fn put_mode(&self, table: u64, born: u64, digest: u64, stable: bool, bytes: &[u8], strict: bool) -> bool {
        if table == 0 {
            return false;
        }
        let start = Self::start(table);
        let mut choice = None;
        for step in 0..KEPT_PROBES.min(N) {
            let slot = &self.slots[(start + step) % N];
            let key = (slot.table.load(Relaxed), slot.born.load(Relaxed), slot.digest.load(Relaxed));
            if key == (table, born, digest) {
                choice = Some(slot);
                break;
            }
            if key.0 == 0 && choice.is_none() {
                choice = Some(slot);
            }
        }
        let slot = choice.unwrap_or(&self.slots[start]);
        let seq = slot.seq.load(Acquire);
        if seq & 1 != 0 || slot.seq.compare_exchange(seq, seq + 1, AcqRel, Relaxed).is_err() {
            return false;
        }
        // The data stores must not move above the odd sequence word.
        std::sync::atomic::fence(Release);
        let held = (slot.table.load(Relaxed), slot.born.load(Relaxed), slot.digest.load(Relaxed)) == (table, born, digest);
        let stable = stable && (!held || slot.meta.load(Relaxed) >> 32 & 1 != 0);
        let mut padded = [0u8; TABLE_BYTES];
        let used = bytes.len().min(TABLE_BYTES);
        padded[..used].copy_from_slice(&bytes[..used]);
        if strict && held {
            let same = slot.meta.load(Relaxed) as u32 as usize == bytes.len()
                && slot.words.iter().zip(padded.chunks_exact(8)).all(|(cell, chunk)| {
                    cell.load(Relaxed) == u64::from_le_bytes(chunk.try_into().unwrap())
                });
            if !same {
                let meta = slot.meta.load(Relaxed);
                slot.meta.store(meta & !(1 << 32), Relaxed);
                slot.seq.store(seq + 2, Release);
                return true;
            }
        }
        slot.table.store(table, Relaxed);
        slot.born.store(born, Relaxed);
        slot.digest.store(digest, Relaxed);
        slot.meta.store(bytes.len() as u64 | u64::from(stable) << 32, Relaxed);
        for (cell, chunk) in slot.words.iter().zip(padded.chunks_exact(8)) {
            cell.store(u64::from_le_bytes(chunk.try_into().unwrap()), Relaxed);
        }
        slot.seq.store(seq + 2, Release);
        true
    }

    pub(super) fn get(&self, table: u64, born: u64, digest: u64) -> Option<KeptCopy> {
        if table == 0 {
            return None;
        }
        let start = Self::start(table);
        for step in 0..KEPT_PROBES.min(N) {
            let slot = &self.slots[(start + step) % N];
            let before = slot.seq.load(Acquire);
            if before & 1 != 0
                || slot.table.load(Relaxed) != table
                || slot.born.load(Relaxed) != born
                || slot.digest.load(Relaxed) != digest
            {
                continue;
            }
            let meta = slot.meta.load(Relaxed);
            let mut bytes = [0u8; TABLE_BYTES];
            for (chunk, cell) in bytes.chunks_exact_mut(8).zip(&slot.words) {
                chunk.copy_from_slice(&cell.load(Relaxed).to_le_bytes());
            }
            std::sync::atomic::fence(Acquire);
            if slot.seq.load(Relaxed) == before {
                return Some(KeptCopy { bytes, len: meta as u32, stable: meta >> 32 & 1 != 0 });
            }
        }
        None
    }
}

static KEPT: Kept<512> = Kept::new();
/// The row path's own store (about 110 KiB). A row copy never probes or evicts the walk's copies.
static KEPT_ROWS: Kept<512> = Kept::new();

impl Receipt {
    fn new(verdict: Verdict) -> Self {
        Self {
            table: 0, digest: 0, index: Descriptor::default(), position: Descriptor::default(),
            vertices: None, slot0_equal: None, optional_bits: 0, born: 0, seq: 0, verdict, bind: None,
        }
    }
}

/// Where a root call came from. A walk has the state run record; a row has the encoder owner instead.
#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    /// The state run record `S = R15 + RBX`.
    Walk { run: u64 },
    /// The owner `C = RBX` of the row consumer: its `u64[C+0xb0]` is the table the root call takes.
    Row { context: u64 },
}

pub(super) struct Run {
    /// The root array address (`RSI` at the setter).
    pub(super) root: u64,
    pub(super) kind: Kind,
    /// The walk's slot mask for this material, when its frame was readable.
    pub(super) mask: Option<u32>,
    /// Absolute address of the renderer global.
    pub(super) renderer: u64,
}

type Read<'a> = dyn FnMut(u64, &mut [u8]) -> Option<()> + 'a;

fn read_word(read: &mut Read<'_>, address: u64) -> Option<u64> {
    let mut word = [0; 8];
    read(address, &mut word)?;
    Some(u64::from_le_bytes(word))
}

/// The bit 6 record: root offset `8*popcount(mask & 0x3f)` holds a pointer to
/// the vertex count (+0) and the BakedShadow descriptor (+0x10).
fn read_bit6(read: &mut Read<'_>, root: u64, mask: u32) -> Option<[u8; 20]> {
    let at = root.checked_add(8 * u64::from((mask & BIT6_SLOTS_MASK).count_ones()))?;
    let record = read_word(read, at).filter(|&record| record != 0)?;
    let mut tail = [0; 20];
    read(record, &mut tail[..4])?;
    read(record.checked_add(BAKED_OFFSET)?, &mut tail[4..])?;
    Some(tail)
}

/// Start of the cull's compacted output, from `[renderer+0xde8]`. An exclusion
/// check only.
pub(in crate::gpu::native_pass) fn compacted_start(read: &mut Read<'_>, global: u64) -> Option<u64> {
    let renderer = read_word(read, global).filter(|&renderer| renderer != 0)?;
    read_word(read, renderer.checked_add(COMPACTED_OFFSET)?).filter(|&start| start != 0)
}

pub(in crate::gpu::native_pass) fn in_compacted(start: u64, bytes: u64, compacted: u64) -> bool {
    bytes != 0 && start < compacted.saturating_add(COMPACTED_BYTES) && compacted < start.saturating_add(bytes)
}

/// Reads and checks one root call. The order of the checks is the order of
/// the exclusive verdict counters.
pub(super) fn observe<const N: usize, const K: usize>(
    read: &mut Read<'_>,
    lives: &Lives<N>,
    kept: &Kept<K>,
    run: Run,
    keep: bool,
) -> Receipt {
    let mut receipt = Receipt::new(Verdict::Unreadable);
    let mut run_words = [0; DESCRIPTOR_BYTES];
    // For a row, the context word and the tag of its root call fold where the walk's run words fold.
    let context_word = match run.kind {
        Kind::Walk { run: at } => {
            if read(at.wrapping_add(8), &mut run_words).is_none() {
                return receipt;
            }
            None
        }
        Kind::Row { context } => {
            let Some(word) = context.checked_add(OWNER_TABLE_OFFSET).and_then(|at| read_word(read, at)) else {
                return receipt;
            };
            run_words[..8].copy_from_slice(&word.to_le_bytes());
            run_words[8..].copy_from_slice(&ROW_RETURN.to_le_bytes());
            Some(word)
        }
    };
    let row = context_word.is_some();
    let Some(table) = read_word(read, run.root) else { return receipt };
    receipt.table = table;
    if table == 0 {
        receipt.verdict = Verdict::NullTable;
        return receipt;
    }
    let mut raw = [0; TABLE_BYTES];
    // The table's lifetime just before the one checked copy, to prove it did not change across it.
    let before = keep.then(|| lives.lookup(table));
    if read(table, &mut raw).is_none() {
        return receipt;
    }
    let slot = |k: usize| Descriptor::decode(&raw[k * DESCRIPTOR_BYTES..]);
    receipt.index = slot(0);
    receipt.position = slot(POSITION);
    receipt.slot0_equal = (!row).then(|| raw[..DESCRIPTOR_BYTES] == run_words);
    let Some(mask) = run.mask else {
        receipt.verdict = Verdict::Bit6Unreadable;
        return receipt;
    };
    receipt.optional_bits = mask & OPTIONAL_MASK;
    if mask & !OPTIONAL_MASK != STATIC_MASK {
        receipt.verdict = Verdict::OtherShape;
        return receipt;
    }
    if context_word.is_some_and(|word| word != table) {
        receipt.verdict = Verdict::RowTableDiffers;
        return receipt;
    }
    debug_assert!(mask & BIT6 != 0);
    let Some(tail) = read_bit6(read, run.root, mask) else {
        receipt.verdict = Verdict::Bit6Unreadable;
        return receipt;
    };
    receipt.vertices = Some(u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]));
    let mut folded = [0; TABLE_BYTES + DESCRIPTOR_BYTES + 20];
    folded[..TABLE_BYTES].copy_from_slice(&raw);
    folded[TABLE_BYTES..TABLE_BYTES + DESCRIPTOR_BYTES].copy_from_slice(&run_words);
    folded[TABLE_BYTES + DESCRIPTOR_BYTES..].copy_from_slice(&tail);
    receipt.digest = fnv1a(&folded);
    let life = lives.lookup(table);
    receipt.born = life.map_or(0, |life| life.born);
    receipt.seq = lives.now();
    receipt.verdict = if raw[POSITION * DESCRIPTOR_BYTES..(POSITION + 1) * DESCRIPTOR_BYTES]
        != raw[POSITION_ALIAS * DESCRIPTOR_BYTES..(POSITION_ALIAS + 1) * DESCRIPTOR_BYTES]
    {
        Verdict::AliasMismatch
    } else if let Some(compacted) = compacted_start(read, run.renderer) {
        // A row's folded words are a context and a tag, not a V#: only the walk decodes them.
        let walk = Descriptor::decode(&run_words);
        if (!row && in_compacted(walk.base, walk.index_bytes(), compacted))
            || in_compacted(receipt.index.base, receipt.index.index_bytes(), compacted)
        {
            Verdict::Compacted
        } else {
            late_verdict(&receipt, life)
        }
    } else {
        Verdict::CompactedUnchecked
    };
    if let (Some(before), Verdict::Valid) = (before, receipt.verdict) {
        // One fixed copy of the bytes already read. Stable: the same birth before and after, not retired.
        let stable = before == life && life.is_some_and(|life| life.born != 0 && life.died == 0);
        if row {
            if kept.put_strict(table, receipt.born, receipt.digest, stable, &raw) {
                row_bump_now(RowCount::Kept);
            }
        } else if kept.put(table, receipt.born, receipt.digest, stable, &raw) {
            KEPT_COPIES.fetch_add(1, Relaxed);
        }
    }
    receipt
}

fn late_verdict(receipt: &Receipt, life: Option<Life>) -> Verdict {
    if life.is_some_and(|life| life.died != 0) {
        Verdict::Stale
    } else if receipt.slot0_equal == Some(false) {
        // Either an alternate slice or a wrong table. The alternate join
        // needs the mesh pointer from Init, so this stays unproven.
        Verdict::Slot0Differs
    } else {
        Verdict::Valid
    }
}

// --------------------------------------------------------------- table API

/// Why the kept table cannot be used. Names are the lane's existing refusal names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::gpu::native_pass) enum TableRefusal {
    /// No receipt, or a read that failed or was partial.
    StateUnread,
    /// A table whose lifetime is unknown or retired, whose length is not 11 entries, or that differs.
    BindingUnproven,
    /// The G6 and G7 proof is not in.
    AwaitingProof,
}

#[allow(dead_code)]
impl TableRefusal {
    pub(in crate::gpu::native_pass) const fn name(self) -> &'static str {
        match self {
            Self::StateUnread => "slot_state_unread",
            Self::BindingUnproven => "slot_binding_unproven",
            Self::AwaitingProof => AWAITING.reason,
        }
    }
}

/// The game's own 176 table bytes with where they were read and which table version they belong to. The title
/// receipt only compares: the draw never takes its value from here. `generation()` is the birth stamp of the
/// table array (`LIVES`), the identity the Reaching version of the field is built on; the table was live (not
/// retired) at the read and still is when this is returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(in crate::gpu::native_pass) struct StreamTable {
    source: u64,
    bytes: [u8; TABLE_BYTES],
    born: u64,
    seq: u64,
}

#[allow(dead_code)]
impl StreamTable {
    /// Address the 176 bytes were read from (`u64[root]`).
    pub(in crate::gpu::native_pass) fn source(&self) -> u64 {
        self.source
    }
    pub(in crate::gpu::native_pass) fn bytes(&self) -> &[u8; TABLE_BYTES] {
        &self.bytes
    }
    /// Always 176: 11 descriptors of 16 bytes.
    pub(in crate::gpu::native_pass) fn len(&self) -> usize {
        TABLE_BYTES
    }
    /// The birth stamp of the table array this was read from. Never 0.
    pub(in crate::gpu::native_pass) fn born(&self) -> u64 {
        self.born
    }
    pub(in crate::gpu::native_pass) fn generation(&self) -> u64 {
        self.born
    }
    /// The lifetime clock when the copy was taken.
    pub(in crate::gpu::native_pass) fn seq(&self) -> u64 {
        self.seq
    }
    /// The 11 V# as 4 little-endian words each, in table order.
    pub(in crate::gpu::native_pass) fn words(&self) -> [[u32; 4]; DESCRIPTORS] {
        std::array::from_fn(|entry| {
            std::array::from_fn(|word| {
                let at = entry * DESCRIPTOR_BYTES + word * 4;
                u32::from_le_bytes([self.bytes[at], self.bytes[at + 1], self.bytes[at + 2], self.bytes[at + 3]])
            })
        })
    }
    /// Compares the game's words (the copy the draw uses) with the kept ones. Only the exact 176 bytes pass.
    pub(in crate::gpu::native_pass) fn compare(&self, game: &[u8]) -> Result<(), TableRefusal> {
        if game.len() == TABLE_BYTES && game == self.bytes {
            Ok(())
        } else {
            Err(TableRefusal::BindingUnproven)
        }
    }
}

/// The kept table of a receipt, or the named refusal. `life_now` is the table's lifetime now. `proved` is the
/// G6 and G7 result. A read that failed, was partial or never happened is `slot_state_unread`. A lifetime that
/// is unknown, retired, reborn or changed across the copy, a length that is not 11 entries, or a bind that
/// disagrees is `slot_binding_unproven`. While G6 and G7 are unproved nothing is credited.
#[allow(dead_code)]
pub(super) fn stream_table<const K: usize>(
    receipt: Option<&Receipt>,
    life_now: Option<Life>,
    store: &Kept<K>,
    proved: bool,
) -> Result<StreamTable, TableRefusal> {
    use TableRefusal::{BindingUnproven, StateUnread};
    let receipt = receipt.ok_or(StateUnread)?;
    let Some(kept) = store.get(receipt.table, receipt.born, receipt.digest) else {
        return Err(match receipt.verdict {
            Verdict::Valid | Verdict::Unreadable | Verdict::NullTable | Verdict::Bit6Unreadable => StateUnread,
            _ => BindingUnproven,
        });
    };
    let live = life_now.is_some_and(|life| life.born == receipt.born && life.died == 0);
    if receipt.verdict != Verdict::Valid
        || kept.len as usize != TABLE_BYTES
        || !kept.stable
        || receipt.born == 0
        || !live
        || stale(receipt, life_now)
        || receipt.bind.is_some_and(|bind| {
            bind.compacted || bind.base != receipt.index.base || bind.count != receipt.index.count
        })
    {
        return Err(BindingUnproven);
    }
    if !proved {
        return Err(TableRefusal::AwaitingProof);
    }
    Ok(StreamTable { source: receipt.table, bytes: kept.bytes, born: receipt.born, seq: receipt.seq })
}

/// The receipt's table against the table's lifetime now, under the G6 and G7 result of this tree.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) fn stream_table_now(receipt: Option<&Receipt>) -> Result<StreamTable, TableRefusal> {
    stream_table(receipt, receipt.and_then(|receipt| LIVES.lookup(receipt.table)), &KEPT, g6_g7_proved())
}

// ------------------------------------------------------------ field state

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct StreamValue {
    pub(in crate::gpu::native_pass) table: u64,
    pub(in crate::gpu::native_pass) digest: u64,
    pub(in crate::gpu::native_pass) index_base: u64,
    pub(in crate::gpu::native_pass) position_base: u64,
    pub(in crate::gpu::native_pass) index_count: u32,
    pub(in crate::gpu::native_pass) vertex_count: u32,
}

fn reason(reason: &'static str, next_rva: u32) -> FieldState<Value> {
    FieldState::Unreadable(TraceId { reason, next_rva })
}

fn verdict_state(verdict: Verdict) -> Option<FieldState<Value>> {
    Some(match verdict {
        Verdict::Valid => return None,
        Verdict::Unreadable => reason("stream_table_unreadable", ROOT_CALL),
        Verdict::NullTable => reason("stream_null_root_table", 0xa233ae),
        Verdict::OtherShape => reason("stream_other_root_shape", 0xa839b2),
        Verdict::Bit6Unreadable => reason("stream_bit6_unreadable", 0xa239ea),
        Verdict::AliasMismatch => reason("stream_position_alias_mismatch", 0xaa11df),
        Verdict::CompactedUnchecked => reason("stream_compacted_range_unchecked", 0x902e5a),
        Verdict::Compacted => reason("stream_compacted_intersection", 0xad8e38),
        Verdict::Stale => reason("stream_table_retired", RETIRE_SITE as u32),
        Verdict::Slot0Differs => reason("stream_slot0_differs_alternate_unproven", 0xa232b3),
        Verdict::RowTableDiffers => reason("stream_row_table_differs", ROW_TABLE_DIFFERS_NEXT),
    })
}

/// The value of `stream.selection` for one member. `life` is the table's
/// lifetime now. `proved` is the G6 and G7 result.
pub(super) fn field_state(receipt: Option<Receipt>, life: Option<Life>, proved: bool) -> FieldState<Value> {
    let Some(receipt) = receipt else { return FieldState::Unseen };
    if let Some(state) = verdict_state(receipt.verdict) {
        return state;
    }
    if stale(&receipt, life) {
        return reason("stream_table_retired", RETIRE_SITE as u32);
    }
    if let Some(bind) = receipt.bind {
        if bind.compacted {
            return reason("stream_bind_in_compacted_range", BIND_SITE as u32);
        }
        if bind.base != receipt.index.base || bind.count != receipt.index.count {
            return reason("stream_bind_differs_from_slot0", BIND_SITE as u32);
        }
    }
    if !proved {
        return FieldState::Unreadable(AWAITING);
    }
    FieldState::Read(Value::Stream(StreamValue {
        table: receipt.table,
        digest: receipt.digest,
        index_base: receipt.index.base,
        position_base: receipt.position.base,
        index_count: receipt.index.count,
        vertex_count: receipt.vertices.unwrap_or(0),
    }))
}

/// Projection at seal: the switch decides which answer the field gives.
pub(super) fn project(receipt: Option<Option<Receipt>>, off: TraceId) -> FieldState<Value> {
    if !enabled() {
        return FieldState::Unreadable(off);
    }
    match receipt {
        None => FieldState::Unseen,
        Some(None) => FieldState::Unreadable(NOT_RECEIVED),
        Some(Some(receipt)) => field_state(Some(receipt), LIVES.lookup(receipt.table), g6_g7_proved()),
    }
}

// ---------------------------------------------------------------- counters

macro_rules! counters {
    ($($variant:ident => $name:literal,)*) => {
        #[derive(Clone, Copy, Debug)]
        #[repr(usize)]
        pub(super) enum Count { $($variant,)* }
        const NAMES: &[&str] = &[$($name,)*];
    };
}

counters! {
    Hits => "hits",
    Valid => "validated",
    Unreadable => "unreadable",
    NullTable => "null_table",
    OtherShape => "other_shape",
    Bit6Unreadable => "bit6_unreadable",
    AliasMismatch => "alias_mismatch",
    CompactedUnchecked => "compacted_unchecked",
    Compacted => "compacted_intersections",
    Stale => "stale",
    Slot0Differs => "alternate_unproven",
    Ordinary => "ordinary",
    PreArm => "pre_arm",
    Bit7 => "root_bit7",
    Bit9 => "root_bit9",
    Binds => "binds",
    BindCompacted => "bind_in_compacted",
    BindUnchecked => "bind_unchecked",
    Installs => "installs",
    Retires => "retires",
    TableDrops => "table_drops",
    RetireUnreadable => "retire_unreadable",
}

const COUNTERS: usize = NAMES.len();
const STRIPES: usize = 16;

#[repr(align(64))]
struct Stripe([AtomicU64; COUNTERS]);

static COUNTS: [Stripe; STRIPES] = [const { Stripe([const { AtomicU64::new(0) }; COUNTERS]) }; STRIPES];
static TAG: AtomicU64 = AtomicU64::new(0);
static NEXT_STRIPE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static STRIPE: Cell<usize> = const { Cell::new(usize::MAX) };
}

fn stripe() -> usize {
    STRIPE.with(|cell| {
        let mut index = cell.get();
        if index == usize::MAX {
            index = NEXT_STRIPE.fetch_add(1, Relaxed) % STRIPES;
            cell.set(index);
        }
        index
    })
}

pub(super) fn bump(epoch: u64, which: Count) {
    if epoch != 0 && TAG.load(Relaxed) == epoch {
        COUNTS[stripe()].0[which as usize].fetch_add(1, Relaxed);
    }
}

struct Example {
    state: AtomicU64,
    words: [AtomicU64; 6],
}

impl Example {
    const fn new() -> Self {
        Self { state: AtomicU64::new(0), words: [const { AtomicU64::new(0) }; 6] }
    }

    fn offer(&self, receipt: &Receipt) {
        if self.state.compare_exchange(0, 1, Relaxed, Relaxed).is_err() {
            return;
        }
        let words = [
            receipt.table, receipt.digest, receipt.position.base, receipt.index.base,
            u64::from(receipt.vertices.unwrap_or(0)) << 32 | u64::from(receipt.index.count),
            verdict_count(receipt.verdict) as u64,
        ];
        for (cell, word) in self.words.iter().zip(words) {
            cell.store(word, Relaxed);
        }
        self.state.store(2, Release);
    }

    fn read(&self) -> Option<[u64; 6]> {
        (self.state.load(Acquire) == 2).then(|| self.words.each_ref().map(|cell| cell.load(Relaxed)))
    }

    fn clear(&self) {
        self.state.store(0, Relaxed);
    }
}

static FIRST_VALID: Example = Example::new();
static FIRST_FAILED: Example = Example::new();

/// Called by the control thread when a reader window arms.
pub(super) fn arm(epoch: u64) {
    // A row record written before this arm can never be taken after it, even under the same epoch tag.
    ROW_GEN.fetch_add(1, AcqRel);
    TAG.store(0, Release);
    for stripe in &COUNTS {
        for cell in &stripe.0 {
            cell.store(0, Relaxed);
        }
    }
    for stripe in &ROW_COUNTS {
        for cell in &stripe.0 {
            cell.store(0, Relaxed);
        }
    }
    FIRST_VALID.clear();
    FIRST_FAILED.clear();
    if enabled() {
        TAG.store(epoch, Release);
    }
}

fn verdict_count(verdict: Verdict) -> Count {
    match verdict {
        Verdict::Valid => Count::Valid,
        Verdict::Unreadable => Count::Unreadable,
        Verdict::NullTable => Count::NullTable,
        Verdict::OtherShape => Count::OtherShape,
        Verdict::Bit6Unreadable => Count::Bit6Unreadable,
        Verdict::AliasMismatch => Count::AliasMismatch,
        Verdict::CompactedUnchecked => Count::CompactedUnchecked,
        Verdict::Compacted => Count::Compacted,
        Verdict::Stale => Count::Stale,
        Verdict::Slot0Differs => Count::Slot0Differs,
        // Rows only, and counted apart in the row set. A walk never gets it.
        Verdict::RowTableDiffers => Count::Unreadable,
    }
}

/// The root call hook. Reads, checks, counts, and returns the receipt.
pub(super) fn capture(epoch: u64, read: &mut Read<'_>, run: Run) -> Receipt {
    let keep = enabled() && epoch != 0 && TAG.load(Relaxed) == epoch;
    let receipt = observe(read, &LIVES, &KEPT, run, keep);
    bump(epoch, Count::Hits);
    bump(epoch, verdict_count(receipt.verdict));
    if receipt.slot0_equal == Some(true) {
        bump(epoch, Count::Ordinary);
    }
    if receipt.born == 0 && receipt.table != 0 && receipt.verdict != Verdict::Unreadable {
        bump(epoch, Count::PreArm);
    }
    if receipt.optional_bits & BIT7 != 0 {
        bump(epoch, Count::Bit7);
    }
    if receipt.optional_bits & BIT9 != 0 {
        bump(epoch, Count::Bit9);
    }
    if TAG.load(Relaxed) == epoch {
        if receipt.verdict == Verdict::Valid {
            FIRST_VALID.offer(&receipt);
        } else if receipt.table != 0 && receipt.digest != 0 {
            FIRST_FAILED.offer(&receipt);
        }
    }
    receipt
}

/// The `+ac33e0` hook: `RDI` is the set, `RSI` the new array, and the array it
/// replaces is read in place at `set+0x58`.
pub(super) fn note_setter(epoch: u64, read: &mut Read<'_>, set: u64, new: u64) {
    let Some(old) = set.checked_add(TABLE_SLOT_OFFSET).and_then(|at| read_word(read, at)) else {
        bump(epoch, Count::RetireUnreadable);
        return;
    };
    note_pair(epoch, &LIVES, old, new);
}

fn note_pair<const N: usize>(epoch: u64, lives: &Lives<N>, old: u64, new: u64) {
    if old != 0 && old != new {
        bump(epoch, if lives.retire(old) { Count::Retires } else { Count::TableDrops });
    }
    if new != 0 && new != old {
        bump(epoch, if lives.install(new) { Count::Installs } else { Count::TableDrops });
    }
}

/// The `+ad8e6f` hook: `RSI` is the index base and `R15D` the count. The
/// result is stored with the latest root receipt of this encoder.
pub(super) fn observe_bind(epoch: u64, read: &mut Read<'_>, global: u64, base: u64, count: u32) -> Bind {
    bump(epoch, Count::Binds);
    let compacted = match compacted_start(read, global) {
        Some(start) => in_compacted(base, 1, start),
        None => {
            bump(epoch, Count::BindUnchecked);
            false
        }
    };
    if compacted {
        bump(epoch, Count::BindCompacted);
    }
    Bind { base, count, compacted }
}

pub(in crate::gpu::native_pass) fn renderer_global() -> u64 {
    crate::jobidle::image_base().wrapping_add(RENDERER_GLOBAL)
}

// -------------------------------------------------------------- row counters

macro_rules! row_counters {
    ($($variant:ident => $name:literal,)*) => {
        #[derive(Clone, Copy, Debug)]
        #[repr(usize)]
        pub(super) enum RowCount { $($variant,)* }
        const ROW_NAMES: &[&str] = &[$($name,)*];
    };
}

// Own set, apart from the walk's: a row never bumps `Hits`, the walk verdicts, `PreArm`, `Ordinary` or FIRST_*.
row_counters! {
    Hits => "row_hits",
    Valid => "row_valid",
    Unreadable => "row_unreadable",
    NullTable => "row_null_table",
    OtherShape => "row_other_shape",
    Bit6Unreadable => "row_bit6_unreadable",
    AliasMismatch => "row_alias_mismatch",
    CompactedUnchecked => "row_compacted_unchecked",
    Compacted => "row_compacted",
    Stale => "row_stale",
    Slot0Differs => "row_alternate_unproven",
    TableDiffers => "row_table_differs",
    PreArm => "row_pre_arm",
    Kept => "row_kept",
    Puts => "row_puts",
    Invalidated => "row_invalidated",
    Discards => "row_discards",
    SlotDrops => "row_slot_drops",
    NoProducer => "row_no_producer",
    Takes => "row_takes",
    Missing => "row_missing",
    Torn => "row_torn",
    Consumed => "row_consumed",
    Second => "row_second",
    Mismatch => "row_mismatch",
    OwnerUnread => "row_owner_unread",
    OwnerDiffers => "row_owner_differs",
    Credited => "row_credited",
    G6r1Admitted => "g6r1_admitted",
    G6r1Unadmitted => "g6r1_unadmitted",
    G6r1PlainDiff => "g6r1_plain_diff",
    G6r1PlainUnread => "g6r1_plain_unread",
    G6r1Buffered => "g6r1_buffered",
    G6r1Root0Diff => "g6r1_root0_diff",
    G6r1Root0Compared => "g6r1_root0_compared",
}

const ROW_COUNTERS: usize = ROW_NAMES.len();

#[repr(align(64))]
struct RowStripe([AtomicU64; ROW_COUNTERS]);

static ROW_COUNTS: [RowStripe; STRIPES] = [const { RowStripe([const { AtomicU64::new(0) }; ROW_COUNTERS]) }; STRIPES];

/// Counts for the armed epoch only, like the walk's `bump`.
fn row_bump(epoch: u64, which: RowCount) {
    if epoch != 0 && TAG.load(Relaxed) == epoch {
        ROW_COUNTS[stripe()].0[which as usize].fetch_add(1, Relaxed);
    }
}

/// For callers that hold no epoch (the take, the discard): the armed epoch is the tag.
fn row_bump_now(which: RowCount) {
    row_bump(TAG.load(Relaxed), which);
}

fn row_verdict_count(verdict: Verdict) -> RowCount {
    match verdict {
        Verdict::Valid => RowCount::Valid,
        Verdict::Unreadable => RowCount::Unreadable,
        Verdict::NullTable => RowCount::NullTable,
        Verdict::OtherShape => RowCount::OtherShape,
        Verdict::Bit6Unreadable => RowCount::Bit6Unreadable,
        Verdict::AliasMismatch => RowCount::AliasMismatch,
        Verdict::CompactedUnchecked => RowCount::CompactedUnchecked,
        Verdict::Compacted => RowCount::Compacted,
        Verdict::Stale => RowCount::Stale,
        Verdict::Slot0Differs => RowCount::Slot0Differs,
        Verdict::RowTableDiffers => RowCount::TableDiffers,
    }
}

fn row_sum(which: RowCount) -> u64 {
    ROW_COUNTS.iter().map(|stripe| stripe.0[which as usize].load(Relaxed)).sum()
}

// ------------------------------------------------------- row record store

/// What a row draw's guard is matched on: the game's own words of the row consumer. `slot` is the Spot slot
/// the consumer was called with (0, 1 or 3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct RowKey {
    pub(in crate::gpu::native_pass) encoder: u64,
    pub(in crate::gpu::native_pass) owner: u64,
    pub(in crate::gpu::native_pass) slot: u64,
    pub(in crate::gpu::native_pass) row: u64,
    pub(in crate::gpu::native_pass) part: u64,
}

/// One row root call as the hook proved it, or nothing when its frame was not proven.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowCall {
    pub(super) key: RowKey,
    /// `RSI` at the root call.
    pub(super) root: u64,
    /// The slot mask the consumer already read.
    pub(super) mask: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum RowState {
    /// The latest root call of this producer, not yet taken.
    Fresh,
    /// Another root call came before the first was taken: which one the draw follows is not proven.
    Second,
    /// Taken, discarded or invalidated. Also an empty slot.
    #[default]
    Consumed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RowRecord {
    epoch: u64,
    generation: u64,
    state: RowState,
    key: RowKey,
    table: u64,
    born: u64,
    life_seq: u64,
    digest: u64,
    verdict: u64,
    /// RAX at `+9f812d` of the next root call's row (the G6r-1 root word compare), 0 when none.
    init_rax: u64,
}

const W_EPOCH: usize = 0;
const W_GEN_STATE: usize = 1;
const W_ENCODER: usize = 2;
const W_OWNER: usize = 3;
const W_SLOT: usize = 4;
const W_ROW: usize = 5;
const W_PART: usize = 6;
const W_TABLE: usize = 7;
const W_BORN: usize = 8;
const W_LIFE: usize = 9;
const W_DIGEST: usize = 10;
const W_VERDICT: usize = 11;
const W_INIT: usize = 12;
const ROW_WORDS: usize = 13;
const ROW_SLOTS: usize = 64;
const ROW_PROBES: usize = 4;
/// Tries at an even sequence word before a read or write gives up. The only waiting there is.
const ROW_TRIES: usize = 8;

fn state_word(generation: u64, state: RowState) -> u64 {
    generation << 8 | match state {
        RowState::Fresh => 1,
        RowState::Second => 2,
        RowState::Consumed => 3,
    }
}

/// One producer's record, 128 bytes, behind a sequence word: even is stable, odd is being written. Every writer
/// (put, invalidate, take, discard, a reclaimer) takes it by a compare-exchange of the sequence from even to odd
/// and checks the producer word again under the odd value.
#[repr(align(64))]
struct RowSlot {
    seq: AtomicU64,
    producer: AtomicU64,
    words: [AtomicU64; ROW_WORDS],
}

impl RowSlot {
    const fn new() -> Self {
        Self { seq: AtomicU64::new(0), producer: AtomicU64::new(0), words: [const { AtomicU64::new(0) }; ROW_WORDS] }
    }

    fn load(&self) -> RowRecord {
        let word = |at: usize| self.words[at].load(Relaxed);
        let packed = word(W_GEN_STATE);
        RowRecord {
            epoch: word(W_EPOCH),
            generation: packed >> 8,
            state: match packed & 0xff {
                1 => RowState::Fresh,
                2 => RowState::Second,
                _ => RowState::Consumed,
            },
            key: RowKey {
                encoder: word(W_ENCODER),
                owner: word(W_OWNER),
                slot: word(W_SLOT),
                row: word(W_ROW),
                part: word(W_PART),
            },
            table: word(W_TABLE),
            born: word(W_BORN),
            life_seq: word(W_LIFE),
            digest: word(W_DIGEST),
            verdict: word(W_VERDICT),
            init_rax: word(W_INIT),
        }
    }

    fn store(&self, record: &RowRecord) {
        let words = [
            (W_EPOCH, record.epoch),
            (W_GEN_STATE, state_word(record.generation, record.state)),
            (W_ENCODER, record.key.encoder),
            (W_OWNER, record.key.owner),
            (W_SLOT, record.key.slot),
            (W_ROW, record.key.row),
            (W_PART, record.key.part),
            (W_TABLE, record.table),
            (W_BORN, record.born),
            (W_LIFE, record.life_seq),
            (W_DIGEST, record.digest),
            (W_VERDICT, record.verdict),
            (W_INIT, record.init_rax),
        ];
        for (at, value) in words {
            self.words[at].store(value, Relaxed);
        }
    }

    /// Takes the slot: the sequence from even to odd by compare-exchange, bounded tries. The sequence word
    /// before it is the proof to release with.
    fn lock(&self) -> Option<u64> {
        for _ in 0..ROW_TRIES {
            let seq = self.seq.load(Acquire);
            if seq & 1 == 0 && self.seq.compare_exchange(seq, seq.wrapping_add(1), AcqRel, Relaxed).is_ok() {
                // The data stores must not move above the odd sequence word.
                std::sync::atomic::fence(Release);
                return Some(seq);
            }
            std::hint::spin_loop();
        }
        None
    }

    fn unlock(&self, seq: u64) {
        self.seq.store(seq.wrapping_add(2), Release);
    }

    /// A consistent read of the producer word and the record, or nothing when a writer holds it for all tries.
    fn snapshot(&self) -> Option<(u64, u64, RowRecord)> {
        for _ in 0..ROW_TRIES {
            let before = self.seq.load(Acquire);
            if before & 1 == 0 {
                let producer = self.producer.load(Relaxed);
                let record = self.load();
                std::sync::atomic::fence(Acquire);
                if self.seq.load(Relaxed) == before {
                    return Some((before, producer, record));
                }
            }
            std::hint::spin_loop();
        }
        None
    }
}

/// A slot held by one writer. Dropping it releases the sequence word.
struct Held<'a> {
    slot: &'a RowSlot,
    seq: u64,
    /// The slot already belonged to this producer. Otherwise its words are another producer's, or empty.
    mine: bool,
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.slot.unlock(self.seq);
    }
}

pub(super) enum Put {
    Wrote { second: bool, init_compared: bool, init_differs: bool },
    Dropped,
}

/// The per-producer "last row root" records. A producer claims a slot once (probes from a hash of it). A slot
/// whose epoch is strictly older than the claimer's may be reclaimed. With no slot to be had nothing is stored.
pub(super) struct RowLast<const N: usize> {
    slots: [RowSlot; N],
}

impl<const N: usize> RowLast<N> {
    pub(super) const fn new() -> Self {
        Self { slots: [const { RowSlot::new() }; N] }
    }

    fn start(producer: u64) -> usize {
        ((producer.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 40) as usize % N
    }

    fn find(&self, producer: u64) -> Option<&RowSlot> {
        (producer != 0).then_some(())?;
        let start = Self::start(producer);
        (0..ROW_PROBES.min(N))
            .map(|step| &self.slots[(start + step) % N])
            .find(|slot| slot.producer.load(Acquire) == producer)
    }

    /// The producer's slot, held. With `claim` (the claimer's epoch) it takes an empty slot or one of a strictly
    /// older epoch when the producer has none. `between` runs after a candidate is chosen and before it is taken:
    /// that is where another writer can get in, and every candidate is checked again once held.
    fn hold(&self, producer: u64, claim: Option<u64>, mut between: impl FnMut()) -> Option<Held<'_>> {
        (producer != 0).then_some(())?;
        let start = Self::start(producer);
        let probes = ROW_PROBES.min(N);
        for step in 0..probes {
            let slot = &self.slots[(start + step) % N];
            if slot.producer.load(Acquire) != producer {
                continue;
            }
            between();
            let seq = slot.lock()?;
            if slot.producer.load(Relaxed) == producer {
                return Some(Held { slot, seq, mine: true });
            }
            // Reclaimed after it was found: it holds another producer's record now.
            slot.unlock(seq);
            return None;
        }
        let epoch = claim?;
        for step in 0..probes {
            let slot = &self.slots[(start + step) % N];
            let seen = slot.producer.load(Acquire);
            if seen != 0 && slot.words[W_EPOCH].load(Relaxed) >= epoch {
                continue;
            }
            between();
            let Some(seq) = slot.lock() else { continue };
            let now = slot.producer.load(Relaxed);
            if now == seen && (now == 0 || slot.words[W_EPOCH].load(Relaxed) < epoch) {
                slot.producer.store(producer, Relaxed);
                return Some(Held { slot, seq, mine: false });
            }
            slot.unlock(seq);
        }
        None
    }

    /// The root hook's write. A record still Fresh under the same epoch and generation means a second root call
    /// came before its draw: the new record is Second.
    pub(super) fn put(
        &self, producer: u64, epoch: u64, generation: u64, key: RowKey, receipt: &Receipt, between: impl FnMut(),
    ) -> Put {
        let Some(held) = self.hold(producer, Some(epoch), between) else { return Put::Dropped };
        let old = if held.mine { held.slot.load() } else { RowRecord::default() };
        let untaken = old.state == RowState::Fresh && old.epoch == epoch && old.generation == generation;
        let init_compared = old.init_rax != 0 && receipt.table != 0;
        let init_differs = init_compared && old.init_rax != receipt.table;
        held.slot.store(&RowRecord {
            epoch,
            generation,
            state: if untaken { RowState::Second } else { RowState::Fresh },
            key,
            table: receipt.table,
            born: receipt.born,
            life_seq: receipt.seq,
            digest: receipt.digest,
            verdict: receipt.verdict.code(),
            init_rax: 0,
        });
        Put::Wrote { second: untaken, init_compared, init_differs }
    }

    /// Sets the producer's record to Consumed. Nothing is claimed: no record, nothing to take later.
    pub(super) fn retire(&self, producer: u64, between: impl FnMut()) -> bool {
        let Some(held) = self.hold(producer, None, between) else { return false };
        let mut record = held.slot.load();
        record.state = RowState::Consumed;
        held.slot.store(&record);
        true
    }

    /// The G6r-1 word of the row's setter, kept for the next root call of this producer to compare.
    pub(super) fn note_init(&self, producer: u64, epoch: u64, rax: u64, between: impl FnMut()) -> bool {
        let Some(held) = self.hold(producer, Some(epoch), between) else { return false };
        let mut record = if held.mine { held.slot.load() } else { RowRecord { epoch, ..RowRecord::default() } };
        record.init_rax = rax;
        held.slot.store(&record);
        true
    }

    /// Marks the version read at `seq` Consumed. Fails when anything wrote the slot since: a take that did not
    /// consume what it read is never credited.
    fn consume(&self, slot: &RowSlot, seq: u64, producer: u64) -> bool {
        if slot.seq.compare_exchange(seq, seq.wrapping_add(1), AcqRel, Relaxed).is_err() {
            return false;
        }
        std::sync::atomic::fence(Release);
        let mine = slot.producer.load(Relaxed) == producer;
        if mine {
            let mut record = slot.load();
            record.state = RowState::Consumed;
            slot.store(&record);
        }
        slot.unlock(seq);
        mine
    }

    #[cfg(test)]
    pub(super) fn peek(&self, producer: u64) -> Option<(RowState, Verdict, RowKey, u64)> {
        let record = self.find(producer)?.snapshot()?.2;
        Some((record.state, Verdict::from_code(record.verdict), record.key, record.table))
    }
}

static ROW_LAST: RowLast<ROW_SLOTS> = RowLast::new();

// ------------------------------------------------------------ row hook side

#[cfg(test)]
thread_local! {
    static GATE_LOADS: Cell<u64> = const { Cell::new(0) };
}

/// Counts the loads of the row gate, for the counting test. Compiled out of the build.
#[inline(always)]
fn gate_load() {
    #[cfg(test)]
    GATE_LOADS.with(|cell| cell.set(cell.get() + 1));
}

#[cfg(test)]
pub(super) fn gate_loads() -> u64 {
    GATE_LOADS.with(Cell::get)
}

/// The row root call's gate. Off: one relaxed load (SWITCH). Unarmed: two (SWITCH, TAG). No reads either way.
pub(super) fn row_armed(epoch: u64) -> bool {
    gate_load();
    if SWITCH.load(Relaxed) == 0 || epoch == 0 {
        return false;
    }
    gate_load();
    TAG.load(Relaxed) == epoch
}

/// The row root call hook. Does nothing, and reads nothing, unless the row path is armed for `epoch`.
pub(super) fn row_root(
    epoch: u64,
    producer: impl FnOnce() -> Option<u64>,
    call: impl FnOnce() -> Option<RowCall>,
    read: &mut Read<'_>,
    renderer: u64,
) {
    if !row_armed(epoch) {
        return;
    }
    let generation = ROW_GEN.load(Acquire);
    row_root_with(&ROW_LAST, &KEPT_ROWS, &LIVES, epoch, generation, producer(), call(), read, renderer, || {});
}

/// Reads the row's receipt and writes the producer's record, or invalidates it when the row's frame is not
/// proven, so an older record can never reach this row's draw.
pub(super) fn row_root_with<const L: usize, const K: usize, const N: usize>(
    last: &RowLast<L>,
    kept: &Kept<K>,
    lives: &Lives<N>,
    epoch: u64,
    generation: u64,
    producer: Option<u64>,
    call: Option<RowCall>,
    read: &mut Read<'_>,
    renderer: u64,
    between: impl FnMut(),
) {
    let Some(producer) = producer.filter(|&producer| producer != 0) else {
        row_bump(epoch, RowCount::NoProducer);
        return;
    };
    let Some(call) = call else {
        if last.retire(producer, between) {
            row_bump(epoch, RowCount::Invalidated);
        }
        return;
    };
    let receipt = observe(
        read, lives, kept,
        Run { root: call.root, kind: Kind::Row { context: call.key.owner }, mask: Some(call.mask), renderer },
        true,
    );
    row_bump(epoch, RowCount::Hits);
    row_bump(epoch, row_verdict_count(receipt.verdict));
    if receipt.born == 0 && receipt.table != 0 && receipt.verdict != Verdict::Unreadable {
        row_bump(epoch, RowCount::PreArm);
    }
    match last.put(producer, epoch, generation, call.key, &receipt, between) {
        Put::Wrote { init_compared, init_differs, .. } => {
            row_bump(epoch, RowCount::Puts);
            if init_compared {
                row_bump(epoch, RowCount::G6r1Root0Compared);
            }
            if init_differs {
                row_bump(epoch, RowCount::G6r1Root0Diff);
            }
        }
        Put::Dropped => row_bump(epoch, RowCount::SlotDrops),
    }
}

// ------------------------------------------------------------- row take API

/// What the take compares the record against: the switch, the armed tag and the row generation now.
#[derive(Clone, Copy, Debug)]
pub(super) struct Gate {
    pub(super) enabled: bool,
    pub(super) tag: u64,
    pub(super) generation: u64,
}

/// The table the root call of this producer's latest row read, for the draw whose guard has these words.
/// `owner` is the encoder owner C that the draw's guard already reads. Every outcome consumes the record.
/// Refusals, in order: `slot_state_unread`, `slot_binding_unproven`, then `awaiting_g6_g7_proof` last. The
/// receipt only compares; the draw never takes its value from here.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) fn take_row_stream(
    producer: u64, encoder: u64, owner: u64, slot: u64, row: u64, part: u64,
) -> Result<StreamTable, TableRefusal> {
    if !enabled() {
        return Err(TableRefusal::StateUnread);
    }
    let gate = Gate { enabled: true, tag: TAG.load(Acquire), generation: ROW_GEN.load(Acquire) };
    take_with(
        &ROW_LAST, &KEPT_ROWS, &LIVES, gate, producer,
        RowKey { encoder, owner, slot, row, part },
        &mut |address: u64, bytes: &mut [u8]| super::state::read(address, bytes, crate::mem::MAP_GEN.load(Acquire)),
        g6_g7_rows_proved(),
    )
}

/// A guard entry that ends without a receipt (no draw), so one lost draw never leaves a record the next draw
/// would read as Second or take.
#[allow(dead_code)]
pub(in crate::gpu::native_pass) fn discard_row_stream(producer: u64) {
    if ROW_LAST.retire(producer, || {}) {
        row_bump_now(RowCount::Discards);
    }
}

pub(super) fn take_with<const L: usize, const K: usize, const N: usize>(
    last: &RowLast<L>,
    kept: &Kept<K>,
    lives: &Lives<N>,
    gate: Gate,
    producer: u64,
    key: RowKey,
    read: &mut Read<'_>,
    proved: bool,
) -> Result<StreamTable, TableRefusal> {
    use TableRefusal::{BindingUnproven, StateUnread};
    row_bump_now(RowCount::Takes);
    let refuse = |count: RowCount, why: TableRefusal| {
        row_bump_now(count);
        Err(why)
    };
    let Some(slot) = last.find(producer) else { return refuse(RowCount::Missing, StateUnread) };
    let Some((seq, owner, record)) = slot.snapshot() else { return refuse(RowCount::Torn, StateUnread) };
    if owner != producer {
        return refuse(RowCount::Missing, StateUnread);
    }
    let result = (|| {
        if !gate.enabled || gate.tag == 0 || record.epoch != gate.tag || record.generation != gate.generation {
            return refuse(RowCount::Missing, StateUnread);
        }
        match record.state {
            RowState::Consumed => return refuse(RowCount::Consumed, StateUnread),
            RowState::Second => return refuse(RowCount::Second, BindingUnproven),
            RowState::Fresh => {}
        }
        if record.key != key {
            return refuse(RowCount::Mismatch, BindingUnproven);
        }
        // The root call that wrote this record may not be the latest one of this row: one that skipped its put
        // leaves the owner's table word at another value. The word is read again, checked, at the take.
        let Some(word) = key.owner.checked_add(OWNER_TABLE_OFFSET).and_then(|at| read_word(read, at)) else {
            return refuse(RowCount::OwnerUnread, StateUnread);
        };
        if word != record.table {
            return refuse(RowCount::OwnerDiffers, BindingUnproven);
        }
        let receipt = Receipt {
            table: record.table,
            born: record.born,
            seq: record.life_seq,
            digest: record.digest,
            ..Receipt::new(Verdict::from_code(record.verdict))
        };
        let table = stream_table(Some(&receipt), lives.lookup(record.table), kept, proved);
        if table.is_ok() {
            row_bump_now(RowCount::Credited);
        }
        table
    })();
    // Every outcome consumes the version it read. A take that cannot is never credited.
    if last.consume(slot, seq, producer) {
        result
    } else if result.is_ok() {
        refuse(RowCount::Torn, StateUnread)
    } else {
        result
    }
}

// ---------------------------------------------------------- G6r-1 counters

/// Return words of the chain at `+9f812d`, as image-relative addresses: `[rsp]`, then `[rbp+8]`, then
/// `[[rbp]+8]`. `0x9f80a0` sets up no frame and is called at `0xabc167`, so `[rsp]` is `0xabc16c`; `0xabc4c4`
/// is the return of `0xabc100` and `0xab5952` the return of `0xabc4b0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InitChain {
    pub(super) leaf: u64,
    pub(super) frame: u64,
    pub(super) outer: u64,
}

pub(super) const ROW_INIT_CHAIN: InitChain = InitChain { leaf: 0xabc16c, frame: 0xabc4c4, outer: 0xab5952 };
const ITEM_PLAIN_OFFSET: u64 = 0x20;
const ITEM_BUFFERED_OFFSET: u64 = 0x38;
const GEO_SET_OFFSET: u64 = 0x70;
const GEO_TABLE_OFFSET: u64 = 0x290;

/// The G6r-1 counters at `+9f812d`: only the admitted chain counts, so `g6r1_admitted == 0` reads as undecided,
/// never as zero violations. `rax` is the word the setter stores at `C+0xb0`. A plain row's must equal
/// `u64[[[item+0x20]+0x70]+0x290]`. A buffered row (`u64[item+0x38] != 0`) is counted apart and stays refused.
/// The word is kept for the next root call of this producer (root word compare, `g6r1_root0_diff`).
#[allow(dead_code)]
pub(super) fn note_row_init(epoch: u64, producer: u64, chain: InitChain, read: &mut Read<'_>, item: u64, rax: u64) {
    if chain != ROW_INIT_CHAIN {
        row_bump(epoch, RowCount::G6r1Unadmitted);
        return;
    }
    row_bump(epoch, RowCount::G6r1Admitted);
    let buffered = item.checked_add(ITEM_BUFFERED_OFFSET).and_then(|at| read_word(read, at));
    match buffered {
        Some(0) => {
            let plain = (|| {
                let geometry = read_word(read, item.checked_add(ITEM_PLAIN_OFFSET)?)?;
                let set = read_word(read, geometry.checked_add(GEO_SET_OFFSET)?)?;
                read_word(read, set.checked_add(GEO_TABLE_OFFSET)?)
            })();
            match plain {
                Some(word) if word == rax => {}
                Some(_) => row_bump(epoch, RowCount::G6r1PlainDiff),
                None => row_bump(epoch, RowCount::G6r1PlainUnread),
            }
        }
        Some(_) => row_bump(epoch, RowCount::G6r1Buffered),
        None => row_bump(epoch, RowCount::G6r1PlainUnread),
    }
    if row_armed(epoch) {
        ROW_LAST.note_init(producer, epoch, rax, || {});
    }
}

// ------------------------------------------------------------------ render

pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str, epoch: u64) {
    if TAG.load(Acquire) != epoch || epoch == 0 {
        return;
    }
    let status = if g6_g7_proved() { "proved" } else { "awaiting_g6_g7_proof" };
    let mut line = format!(
        "NPASS STREAM label={label} field=stream.selection class=2 switch=stream_receipts status={status}"
    );
    for (index, name) in NAMES.iter().enumerate() {
        let sum: u64 = COUNTS.iter().map(|stripe| stripe.0[index].load(Relaxed)).sum();
        let _ = write!(line, " {name}={sum}");
    }
    let _ = write!(line, " unknown_vs=unavailable init_join=unavailable");
    let _ = writeln!(out, "{line}");
    let walk = WALK_PROOF.refusal(ProofGate::now());
    let rows = row_refusal();
    let _ = writeln!(out,
        "NPASS STREAM_PROOF label={label} field=stream.selection walk={} walk_reason={} rows={} rows_reason={}",
        if walk.is_none() { "proved" } else { "refused" }, walk.unwrap_or("proved"),
        if rows.is_none() { "proved" } else { "refused" }, rows.unwrap_or("proved"));
    for (name, example) in [("valid", &FIRST_VALID), ("failed", &FIRST_FAILED)] {
        if let Some([table, digest, position, index, counts, verdict]) = example.read() {
            let verdict = if name == "failed" {
                format!(" verdict={}", NAMES.get(verdict as usize).copied().unwrap_or("unknown"))
            } else {
                String::new()
            };
            let _ = writeln!(out,
                "NPASS STREAM_FIRST label={label} which={name} table={table:#x} digest={digest:#x} position_base={position:#x} index_base={index:#x} vertices={} index_count={}{verdict}",
                counts >> 32, counts as u32);
        }
    }
    render_rows(out, label);
}

/// The row path's own line: its counters, and the G6r-1 state. `g6r1_state` is `undecided` until the proof
/// hook has admitted a chain, then `clean` or `violations`; it never reads clean by default.
fn render_rows(out: &mut String, label: &str) {
    let status = if g6_g7_rows_proved() { "proved" } else { "awaiting_g6_g7_proof" };
    let mut line = format!(
        "NPASS STREAM_ROWS label={label} field=stream.selection class=2 switch=stream_receipts status={status}"
    );
    for (index, name) in ROW_NAMES.iter().enumerate() {
        let sum: u64 = ROW_COUNTS.iter().map(|stripe| stripe.0[index].load(Relaxed)).sum();
        let _ = write!(line, " {name}={sum}");
    }
    let _ = writeln!(out, "{line} g6r1_state={}", g6r1_state());
}

fn g6r1_state() -> &'static str {
    let violations = row_sum(RowCount::G6r1PlainDiff) + row_sum(RowCount::G6r1Root0Diff);
    // A violation is decisive whatever else is missing. Clean needs a chain admitted, a root word compare done
    // and nothing unread; anything else is undecided.
    if violations != 0 {
        "violations"
    } else if row_sum(RowCount::G6r1Admitted) == 0
        || row_sum(RowCount::G6r1Root0Compared) == 0
        || row_sum(RowCount::G6r1PlainUnread) != 0
    {
        "undecided"
    } else {
        "clean"
    }
}

/// The statics (switch, tag, row generation, counters) are shared by the tests that arm them, here and in the
/// bindings group.
#[cfg(test)]
pub(super) fn serial() -> crate::mem::test_state::GroupGuard {
    crate::mem::test_state::STREAMS.lock()
}

/// The production record of a producer, for the tests of the row hook.
#[cfg(test)]
pub(super) fn row_peek(producer: u64) -> Option<(RowState, Verdict, RowKey, u64)> {
    ROW_LAST.peek(producer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const ROOT: u64 = 0x10_0000;
    const RUN: u64 = 0x20_0000;
    const TABLE: u64 = 0x30_0000;
    const RECORD: u64 = 0x40_0000;
    const RENDERER: u64 = 0x50_0000;
    const GLOBAL: u64 = 0x60_0000;
    const COMPACTED: u64 = 0x1_0000_0000;
    const MASK: u32 = 0x15b;

    fn descriptor(base: u64, stride: u32, count: u32, format: u32) -> [u8; 16] {
        let mut raw = [0; 16];
        raw[..4].copy_from_slice(&(base as u32).to_le_bytes());
        raw[4..8].copy_from_slice(&((((base >> 32) as u32) & 0xffff) | stride << 16).to_le_bytes());
        raw[8..12].copy_from_slice(&count.to_le_bytes());
        raw[12..].copy_from_slice(&format.to_le_bytes());
        raw
    }

    struct Memory(HashMap<u64, Vec<u8>>);

    impl Memory {
        fn read(&self, address: u64, bytes: &mut [u8]) -> Option<()> {
            let (start, data) = self.0.iter().map(|(start, data)| (*start, data)).find(|(start, data)| {
                address >= *start && address + bytes.len() as u64 <= *start + data.len() as u64
            })?;
            let at = (address - start) as usize;
            bytes.copy_from_slice(&data[at..at + bytes.len()]);
            Some(())
        }
    }

    fn put(memory: &mut Memory, address: u64, bytes: &[u8]) {
        memory.0.insert(address, bytes.to_vec());
    }

    /// An ordinary static mesh: indices at 0x8000_0000, positions at 0x9000_0000.
    fn mesh() -> (Memory, [u8; TABLE_BYTES]) {
        let mut memory = Memory(HashMap::new());
        let mut table = [0; TABLE_BYTES];
        let index = descriptor(0x8000_0000, 2, 300, 0x1a);
        let position = descriptor(0x9000_0000, 12, 100, 0x2c);
        table[..16].copy_from_slice(&index);
        table[16..32].copy_from_slice(&position);
        for k in 2..DESCRIPTORS {
            table[k * 16..(k + 1) * 16].copy_from_slice(&descriptor(0x9100_0000 + k as u64 * 0x1000, 8, 100, 0x10 + k as u32));
        }
        table[9 * 16..10 * 16].copy_from_slice(&position);
        // Root offset of bit 6 under 0x15b is 0x20.
        let mut root = [0; 0x40];
        root[..8].copy_from_slice(&TABLE.to_le_bytes());
        root[0x20..0x28].copy_from_slice(&RECORD.to_le_bytes());
        put(&mut memory, ROOT, &root);
        put(&mut memory, TABLE, &table);
        let mut record = [0; 0x20];
        record[..4].copy_from_slice(&100u32.to_le_bytes());
        record[0x10..].copy_from_slice(&descriptor(0xa000_0000, 1, 100, 0x18));
        put(&mut memory, RECORD, &record);
        let mut run = [0; 0x20];
        run[8..24].copy_from_slice(&index);
        put(&mut memory, RUN, &run);
        put(&mut memory, GLOBAL, &RENDERER.to_le_bytes());
        let mut renderer = [0; 0xe00];
        renderer[0xde8..0xdf0].copy_from_slice(&COMPACTED.to_le_bytes());
        put(&mut memory, RENDERER, &renderer);
        (memory, table)
    }

    fn run() -> Run {
        Run { root: ROOT, kind: Kind::Walk { run: RUN }, mask: Some(MASK), renderer: GLOBAL }
    }

    fn look(memory: &Memory, lives: &Lives<8>, run: Run) -> Receipt {
        observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), lives, &Kept::<8>::new(), run, false)
    }

    fn look_keep(memory: &Memory, lives: &Lives<8>, kept: &Kept<8>, run: Run) -> Receipt {
        observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), lives, kept, run, true)
    }

    #[test]
    fn descriptor_decode_matches_the_title_layout() {
        let raw = descriptor(0x1_2345_6789, 36, 77, 0xabcd);
        let decoded = Descriptor::decode(&raw);
        assert_eq!(decoded, Descriptor { base: 0x1_2345_6789, stride: 36, count: 77, format: 0xabcd });
        // Bits above the 14 bit stride field and above the 16 bit base high do not leak.
        let mut raw = descriptor(0x2_0000_0001, 4, 5, 6);
        raw[6..8].copy_from_slice(&0xc000u16.to_le_bytes());
        assert_eq!(Descriptor::decode(&raw).stride, 0);
    }

    #[test]
    fn ordinary_run_is_valid_and_reads_in_place() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        lives.install(TABLE);
        let receipt = look(&memory, &lives, run());
        assert_eq!(receipt.verdict, Verdict::Valid);
        assert_eq!(receipt.slot0_equal, Some(true));
        assert_eq!(receipt.vertices, Some(100));
        assert_eq!(receipt.position.base, 0x9000_0000);
        assert_eq!(receipt.index, Descriptor { base: 0x8000_0000, stride: 2, count: 300, format: 0x1a });
        assert_eq!(receipt.born, 1);
        assert_ne!(receipt.digest, 0);
        assert_eq!(field_state(Some(receipt), lives.lookup(TABLE), false), FieldState::Unreadable(AWAITING));
        match field_state(Some(receipt), lives.lookup(TABLE), true) {
            FieldState::Read(Value::Stream(value)) => {
                assert_eq!((value.table, value.index_base, value.index_count), (TABLE, 0x8000_0000, 300));
                assert_eq!((value.position_base, value.vertex_count), (0x9000_0000, 100));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn null_table_and_unreadable_table_do_not_open_the_field() {
        let (mut memory, _) = mesh();
        let lives = Lives::<8>::new();
        let mut root = [0; 0x40];
        root[0x20..0x28].copy_from_slice(&RECORD.to_le_bytes());
        put(&mut memory, ROOT, &root);
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::NullTable);
        root[..8].copy_from_slice(&0xdead_0000u64.to_le_bytes());
        put(&mut memory, ROOT, &root);
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::Unreadable);
        let receipt = look(&memory, &lives, run());
        assert!(matches!(field_state(Some(receipt), None, true), FieldState::Unreadable(t) if t.reason == "stream_table_unreadable"));
    }

    #[test]
    fn alias_mismatch_blocks_even_when_everything_else_agrees() {
        let (mut memory, mut table) = mesh();
        table[9 * 16 + 8] ^= 1;
        put(&mut memory, TABLE, &table);
        let lives = Lives::<8>::new();
        let receipt = look(&memory, &lives, run());
        assert_eq!(receipt.verdict, Verdict::AliasMismatch);
        assert_eq!(receipt.slot0_equal, Some(true));
    }

    #[test]
    fn slot0_difference_is_kept_apart_as_alternate_unproven() {
        let (mut memory, _) = mesh();
        let mut run_bytes = [0; 0x20];
        run_bytes[8..24].copy_from_slice(&descriptor(0x8800_0000, 2, 300, 0x1a));
        put(&mut memory, RUN, &run_bytes);
        let lives = Lives::<8>::new();
        let receipt = look(&memory, &lives, run());
        assert_eq!(receipt.verdict, Verdict::Slot0Differs);
        assert_eq!(receipt.slot0_equal, Some(false));
        assert!(matches!(field_state(Some(receipt), None, true), FieldState::Unreadable(t) if t.reason == "stream_slot0_differs_alternate_unproven"));
    }

    #[test]
    fn neighboring_descriptor_in_the_compacted_range_does_not_count() {
        let (mut memory, mut table) = mesh();
        // Descriptor 2 (color 0) lies inside the compacted buffer. Slot 0 does not.
        table[32..48].copy_from_slice(&descriptor(COMPACTED + 0x100, 4, 10, 0x10));
        put(&mut memory, TABLE, &table);
        let lives = Lives::<8>::new();
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::Valid);
    }

    #[test]
    fn original_index_inside_the_compacted_range_is_excluded() {
        let (mut memory, mut table) = mesh();
        let inside = descriptor(COMPACTED + 0x1000, 4, 12, 0x1b);
        table[..16].copy_from_slice(&inside);
        put(&mut memory, TABLE, &table);
        let mut run_bytes = [0; 0x20];
        run_bytes[8..24].copy_from_slice(&inside);
        put(&mut memory, RUN, &run_bytes);
        let lives = Lives::<8>::new();
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::Compacted);
        // An index that ends exactly at the start of the range does not touch it.
        let touching = descriptor(COMPACTED - 48, 4, 12, 0x1b);
        table[..16].copy_from_slice(&touching);
        put(&mut memory, TABLE, &table);
        run_bytes[8..24].copy_from_slice(&touching);
        put(&mut memory, RUN, &run_bytes);
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::Valid);
        // One element more reaches into it.
        let reaching = descriptor(COMPACTED - 44, 4, 12, 0x1b);
        table[..16].copy_from_slice(&reaching);
        put(&mut memory, TABLE, &table);
        run_bytes[8..24].copy_from_slice(&reaching);
        put(&mut memory, RUN, &run_bytes);
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::Compacted);
    }

    #[test]
    fn missing_renderer_leaves_the_range_unchecked() {
        let (mut memory, _) = mesh();
        put(&mut memory, GLOBAL, &0u64.to_le_bytes());
        let lives = Lives::<8>::new();
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::CompactedUnchecked);
    }

    #[test]
    fn bit6_needs_a_readable_record_and_a_known_mask() {
        let (mut memory, _) = mesh();
        let lives = Lives::<8>::new();
        let unknown = Run { mask: None, ..run() };
        assert_eq!(look(&memory, &lives, unknown).verdict, Verdict::Bit6Unreadable);
        let mut root = [0; 0x40];
        root[..8].copy_from_slice(&TABLE.to_le_bytes());
        put(&mut memory, ROOT, &root);
        assert_eq!(look(&memory, &lives, run()).verdict, Verdict::Bit6Unreadable);
        // A different static shape is not this walk's family.
        let other = Run { mask: Some(0x15f), ..run() };
        assert_eq!(look(&memory, &lives, other).verdict, Verdict::OtherShape);
    }

    #[test]
    fn optional_root_bits_are_reported_apart() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        // Bits 7 and 9 move the bit 6 record, so give the mask without them
        // and check the bit flags the reader reports for the wider masks.
        let wide = Run { mask: Some(MASK | BIT7 | BIT9), ..run() };
        let receipt = look(&memory, &lives, wide);
        // The base mask 0x15b already holds optional bit 4.
        assert_eq!(receipt.optional_bits, OPTIONAL_MASK);
        assert!(receipt.optional_bits & BIT7 != 0 && receipt.optional_bits & BIT9 != 0);
        assert_eq!(look(&memory, &lives, run()).optional_bits, 0x10);
    }

    #[test]
    fn retirement_before_the_walk_blocks_and_after_does_not() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        lives.install(TABLE);
        let before = look(&memory, &lives, run());
        assert_eq!(before.verdict, Verdict::Valid);
        // Retired after the read: the walk's bytes were the live ones.
        lives.retire(TABLE);
        assert!(!stale(&before, lives.lookup(TABLE)));
        // A later read of a retired table is stale at the walk.
        let after = look(&memory, &lives, run());
        assert_eq!(after.verdict, Verdict::Stale);
        assert!(matches!(field_state(Some(after), lives.lookup(TABLE), true), FieldState::Unreadable(t) if t.reason == "stream_table_retired"));
    }

    #[test]
    fn address_reuse_gives_the_old_receipt_a_new_birth_to_fail_against() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        lives.install(TABLE);
        let first = look(&memory, &lives, run());
        lives.retire(TABLE);
        lives.install(TABLE);
        let now = lives.lookup(TABLE);
        assert_eq!(now.unwrap().died, 0);
        assert!(stale(&first, now));
        assert!(matches!(field_state(Some(first), now, true), FieldState::Unreadable(t) if t.reason == "stream_table_retired"));
        // A receipt taken after the reuse matches the new birth.
        let second = look(&memory, &lives, run());
        assert_eq!(second.verdict, Verdict::Valid);
        assert!(!stale(&second, now));
    }

    #[test]
    fn pre_arm_mesh_is_live_with_no_birth() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        let receipt = look(&memory, &lives, run());
        assert_eq!((receipt.verdict, receipt.born), (Verdict::Valid, 0));
        assert!(!stale(&receipt, None));
        // A later install of the same address is a different array.
        lives.install(TABLE);
        assert!(stale(&receipt, lives.lookup(TABLE)));
    }

    #[test]
    fn full_life_table_drops_and_never_waits() {
        let lives = Lives::<2>::new();
        let mut kept = 0;
        for key in (1..=12u64).map(|k| k * 0x1000) {
            kept += usize::from(lives.install(key));
        }
        assert!(kept <= 2 && kept >= 1);
        assert!(!lives.install(0));
        assert!(!lives.retire(0));
        assert_eq!(lives.lookup(0), None);
    }

    #[test]
    fn setter_pair_retires_the_old_array_and_births_the_new() {
        let lives = Lives::<8>::new();
        note_pair(0, &lives, 0, 0x1000);
        note_pair(0, &lives, 0x1000, 0x2000);
        assert_eq!(lives.lookup(0x1000).map(|l| l.died != 0), Some(true));
        assert_eq!(lives.lookup(0x2000).map(|l| (l.born != 0, l.died)), Some((true, 0)));
        // Destruction passes a null new array. Setting the same array again is no event.
        note_pair(0, &lives, 0x2000, 0);
        assert_eq!(lives.lookup(0x2000).map(|l| l.died != 0), Some(true));
        let before = lives.now();
        note_pair(0, &lives, 0x3000, 0x3000);
        assert_eq!(lives.now(), before);
    }

    #[test]
    fn bind_must_agree_with_slot0_and_stay_out_of_the_compacted_range() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        lives.install(TABLE);
        let mut receipt = look(&memory, &lives, run());
        let life = lives.lookup(TABLE);
        receipt.bind = Some(Bind { base: 0x8000_0000, count: 300, compacted: false });
        assert_eq!(field_state(Some(receipt), life, false), FieldState::Unreadable(AWAITING));
        receipt.bind = Some(Bind { base: 0x8000_0000, count: 302, compacted: false });
        assert!(matches!(field_state(Some(receipt), life, true), FieldState::Unreadable(t) if t.reason == "stream_bind_differs_from_slot0"));
        receipt.bind = Some(Bind { base: COMPACTED, count: 300, compacted: true });
        assert!(matches!(field_state(Some(receipt), life, true), FieldState::Unreadable(t) if t.reason == "stream_bind_in_compacted_range"));
        let mut read = |a: u64, b: &mut [u8]| memory.read(a, b);
        assert!(!in_compacted(0x8000_0000, 1, COMPACTED));
        assert!(observe_bind(0, &mut read, GLOBAL, COMPACTED + 4, 3).compacted);
        assert!(!observe_bind(0, &mut read, GLOBAL, 0x8000_0000, 3).compacted);
    }

    #[test]
    fn switch_counters_and_projection_share_one_serial_test() {
        let _serial = serial();
        let sum = |which: Count| -> u64 {
            COUNTS.iter().map(|stripe| stripe.0[which as usize].load(Relaxed)).sum()
        };
        // The off switch leaves counting off, selects no optional site, and
        // keeps the title's old answer for the field.
        set_switch(false);
        arm(9);
        assert_eq!(TAG.load(Relaxed), 0);
        assert!(!wants(RETIRE_SITE) && !wants(BIND_SITE));
        let old = TraceId { reason: "bindings_g6_vertex_stream", next_rva: 0xa23318 };
        assert_eq!(project(Some(None), old), FieldState::Unreadable(old));
        assert_eq!(project(None, old), FieldState::Unreadable(old));
        set_switch(true);
        assert!(wants(RETIRE_SITE) && wants(BIND_SITE));
        assert!(!wants(0xab629c));
        assert_eq!(project(None, old), FieldState::Unseen);
        assert_eq!(project(Some(None), old), FieldState::Unreadable(NOT_RECEIVED));
        arm(9);
        bump(9, Count::Hits);
        bump(8, Count::Hits);
        bump(0, Count::Hits);
        std::thread::spawn(|| bump(9, Count::Hits)).join().unwrap();
        assert_eq!(sum(Count::Hits), 2);
        let mut out = String::new();
        render(&mut out, "T", 9);
        assert!(out.starts_with("NPASS STREAM label=T field=stream.selection class=2 switch=stream_receipts status=awaiting_g6_g7_proof hits=2 "), "{out}");
        assert!(out.lines().next().unwrap().ends_with("unknown_vs=unavailable init_join=unavailable"), "{out}");
        // The row path prints its own line, after the walk's, with every row counter and the G6r-1 state.
        assert!(out.contains("NPASS STREAM_ROWS label=T field=stream.selection class=2 switch=stream_receipts status=awaiting_g6_g7_proof row_hits=0 "), "{out}");
        assert!(out.trim_end().ends_with("g6r1_state=undecided"), "{out}");
        arm(10);
        assert_eq!(sum(Count::Hits), 0);
        let mut out = String::new();
        render(&mut out, "T", 9);
        assert!(out.is_empty());
        set_switch(false);
        arm(11);
        render(&mut out, "T", 11);
        assert!(out.is_empty());
    }

    // ---- the kept table (item 5)

    #[test]
    fn the_table_is_kept_and_matches_the_game_words() {
        let (memory, table) = mesh();
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let receipt = look_keep(&memory, &lives, &store, run());
        let kept = stream_table(Some(&receipt), lives.lookup(TABLE), &store, true).expect("kept");
        assert_eq!((kept.source(), kept.len(), kept.born()), (TABLE, 176, 1));
        assert_eq!(kept.bytes(), &table);
        assert_eq!(kept.compare(&table), Ok(()));
        let words = kept.words();
        assert_eq!(words[0], [0x8000_0000, 2 << 16, 300, 0x1a]);
        assert_eq!(words[10][3], 0x10 + 10);
        let mut other = table;
        other[17 * 4] ^= 1;
        assert_eq!(kept.compare(&other).unwrap_err().name(), "slot_binding_unproven");
        // A receipt taken without arming keeps nothing and refuses by name.
        let empty = Kept::<8>::new();
        let plain = look(&memory, &lives, run());
        assert!(empty.get(TABLE, plain.born, plain.digest).is_none());
        assert_eq!(stream_table(Some(&plain), lives.lookup(TABLE), &empty, true).unwrap_err().name(), "slot_state_unread");
        // The receipt is not widened: its size is part of the reserved pool.
        assert!(std::mem::size_of::<Receipt>() <= 112);
    }

    #[test]
    fn a_short_or_failed_read_refuses() {
        let (mut memory, table) = mesh();
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        // Only 100 of the 176 bytes are mapped: the checked read fails, nothing is kept.
        put(&mut memory, TABLE, &table[..100]);
        let partial = look_keep(&memory, &lives, &store, run());
        assert_eq!(partial.verdict, Verdict::Unreadable);
        assert!(store.get(TABLE, 1, partial.digest).is_none());
        assert_eq!(stream_table(Some(&partial), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_state_unread");
        assert_eq!(stream_table(None, None, &store, true).unwrap_err().name(), "slot_state_unread");
        // A kept copy whose length is not exactly 11 entries is refused.
        put(&mut memory, TABLE, &table);
        let receipt = look_keep(&memory, &lives, &store, run());
        for len in [0usize, 175, 177] {
            assert!(store.put(TABLE, 1, receipt.digest, true, &vec![0xaa; len]));
            assert_eq!(stream_table(Some(&receipt), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven", "{len}");
        }
        // A compare against a short game table refuses.
        assert!(store.put(TABLE, 1, receipt.digest, true, &table));
        let kept = stream_table(Some(&receipt), lives.lookup(TABLE), &store, true).unwrap();
        assert_eq!(kept.compare(&table[..175]).unwrap_err().name(), "slot_binding_unproven");
    }

    #[test]
    fn an_unknown_or_retired_lifetime_refuses() {
        let (memory, _) = mesh();
        // Never installed since the arm: the version is unknown.
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        let unknown = look_keep(&memory, &lives, &store, run());
        assert_eq!(unknown.born, 0);
        assert_eq!(stream_table(Some(&unknown), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven");
        // Retired before the read.
        lives.install(TABLE);
        lives.retire(TABLE);
        let retired = look_keep(&memory, &lives, &store, run());
        assert_eq!(stream_table(Some(&retired), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven");
        // Live at the read, retired or reborn before the CP uses it.
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let live = look_keep(&memory, &lives, &store, run());
        assert!(stream_table(Some(&live), lives.lookup(TABLE), &store, true).is_ok());
        lives.retire(TABLE);
        assert_eq!(stream_table(Some(&live), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven");
        lives.install(TABLE);
        assert_eq!(stream_table(Some(&live), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven");
        assert_eq!(stream_table(Some(&live), None, &store, true).unwrap_err().name(), "slot_binding_unproven");
    }

    #[test]
    fn a_rebirth_between_the_reads_refuses() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        lives.install(TABLE);
        // A rebirth during the first attempt is retried: the pair returned is one that existed together.
        let mut reborn = false;
        let settled = lives.lookup_with(TABLE, || {
            if !reborn {
                reborn = true;
                lives.retire(TABLE);
                lives.install(TABLE);
            }
        });
        assert!(reborn);
        assert_eq!(settled, lives.lookup(TABLE));
        assert_eq!(settled.map(|life| life.died), Some(0));
        // A rebirth during the 176 byte copy leaves the copy unproven.
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let mut reborn = false;
        let receipt = observe(
            &mut |address: u64, bytes: &mut [u8]| {
                if address == TABLE && !reborn {
                    reborn = true;
                    lives.retire(TABLE);
                    lives.install(TABLE);
                }
                memory.read(address, bytes)
            },
            &lives,
            &store,
            run(),
            true,
        );
        assert!(reborn);
        assert_eq!(stream_table(Some(&receipt), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven");
        // A retirement during the copy does too.
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let receipt = observe(
            &mut |address: u64, bytes: &mut [u8]| {
                if address == TABLE {
                    lives.retire(TABLE);
                }
                memory.read(address, bytes)
            },
            &lives,
            &store,
            run(),
            true,
        );
        assert_eq!(stream_table(Some(&receipt), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven");
    }

    #[test]
    fn a_lookup_between_the_two_install_stores_reads_retired() {
        let lives = Lives::<8>::new();
        lives.install(TABLE);
        lives.retire(TABLE);
        let retired = lives.lookup(TABLE).unwrap();
        assert!(retired.died != 0);
        // The lookup lands exactly between the birth store and the death clear of the rebirth.
        let mut seen = None;
        assert!(lives.install_with(TABLE, || seen = lives.lookup(TABLE)));
        let torn = seen.expect("known key");
        assert!(torn.died != 0, "a torn read must look retired, saw {torn:?}");
        assert_eq!(lives.lookup(TABLE).map(|life| life.died), Some(0));
    }

    #[test]
    fn a_torn_read_of_a_known_key_is_never_absent_or_live() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let receipt = look_keep(&memory, &lives, &store, run());
        assert_eq!(receipt.verdict, Verdict::Valid);
        // A tear that never settles within the bound is not absent: it reads as a retired birth.
        let mut attempts = 0;
        let torn = lives.lookup_with(TABLE, || {
            attempts += 1;
            lives.retire(TABLE);
            lives.install(TABLE);
        });
        assert!(attempts > 1 && attempts <= 16, "bounded retries, {attempts}");
        let torn = torn.expect("a known key is never absent");
        assert!(torn.died != 0);
        assert_eq!(late_verdict(&receipt, Some(torn)), Verdict::Stale);
        assert!(stale(&receipt, Some(torn)));
        assert_eq!(stream_table(Some(&receipt), Some(torn), &store, true).unwrap_err().name(), "slot_binding_unproven");
        assert!(matches!(field_state(Some(receipt), Some(torn), true), FieldState::Unreadable(t) if t.reason == "stream_table_retired"));
        // Only an absent key is None.
        assert_eq!(lives.lookup(0x7777_0000), None);
    }

    #[test]
    fn a_torn_projection_never_matches_a_receipt_with_no_birth() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        // The key is absent at the read: a Valid receipt with no birth.
        let receipt = look_keep(&memory, &lives, &store, run());
        assert_eq!((receipt.verdict, receipt.born), (Verdict::Valid, 0));
        // It is installed later and the projection then reads a tear that never settles.
        lives.install(TABLE);
        let torn = lives.lookup_with(TABLE, || {
            lives.retire(TABLE);
            lives.install(TABLE);
        });
        let torn = torn.expect("a known key is never absent");
        assert_ne!(torn.born, receipt.born);
        assert!(stale(&receipt, Some(torn)));
        assert!(matches!(field_state(Some(receipt), Some(torn), true), FieldState::Unreadable(t) if t.reason == "stream_table_retired"));
        assert_eq!(stream_table(Some(&receipt), Some(torn), &store, true).unwrap_err().name(), "slot_binding_unproven");
    }

    #[test]
    fn a_copy_belongs_to_its_own_receipt() {
        let (mut memory, table) = mesh();
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let first = look_keep(&memory, &lives, &store, run());
        // The game's words change with no lifetime event: a second receipt on the same key.
        let mut changed = table;
        changed[3 * 16] ^= 0x55;
        put(&mut memory, TABLE, &changed);
        let second = look_keep(&memory, &lives, &store, run());
        assert_eq!((first.table, first.born), (second.table, second.born));
        assert_ne!(first.digest, second.digest);
        let own = stream_table(Some(&first), lives.lookup(TABLE), &store, true);
        assert!(own.as_ref().map_or(true, |kept| kept.bytes() == &table), "R1 never gets R2's copy");
        let other = stream_table(Some(&second), lives.lookup(TABLE), &store, true).unwrap();
        assert_eq!(other.bytes(), &changed);
        // An unstable receipt never borrows the stable flag of a later one on the same copy.
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        put(&mut memory, TABLE, &table);
        let mut reborn = false;
        let unstable = observe(
            &mut |address: u64, bytes: &mut [u8]| {
                if address == TABLE && !reborn {
                    reborn = true;
                    lives.retire(TABLE);
                    lives.install(TABLE);
                }
                memory.read(address, bytes)
            },
            &lives,
            &store,
            run(),
            true,
        );
        let later = look_keep(&memory, &lives, &store, run());
        assert_eq!((unstable.born, unstable.digest), (later.born, later.digest));
        for receipt in [&unstable, &later] {
            assert_eq!(stream_table(Some(receipt), lives.lookup(TABLE), &store, true).unwrap_err().name(), "slot_binding_unproven");
        }
    }

    // Successful observers count globally even when their destination
    // store is private. Run global-delta assertions in their own harness.
    fn counts_in_child(name: &str) -> bool {
        const MARK: &str = "DS_TEST_STREAM_COPY_COUNTS";
        if std::env::var_os(MARK).is_some() {
            return true;
        }
        let (_, module) = module_path!().split_once("::").expect("test module");
        let test = format!("{module}::{name}");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test])
            .env(MARK, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
        false
    }

    #[test]
    fn a_dropped_put_is_not_counted_as_a_copy() {
        if !counts_in_child("a_dropped_put_is_not_counted_as_a_copy") {
            return;
        }
        let _serial = serial();
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        let busy = Kept::<1>::new();
        busy.slots[0].seq.store(1, Relaxed);
        let shared_before = kept_copies();
        let other = Kept::<8>::new();
        // A different successful observer is enough to move the count even
        // while this test owns the serial guard and our store is busy.
        let other_receipt = look_keep(&memory, &lives, &other, run());
        assert_eq!(other_receipt.verdict, Verdict::Valid);
        assert_eq!(kept_copies(), shared_before + 1);
        let before = kept_copies();
        let receipt = observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), &lives, &busy, run(), true);
        assert_eq!(receipt.verdict, Verdict::Valid);
        assert_eq!(kept_copies(), before);
        assert_eq!(stream_table(Some(&receipt), None, &busy, true).unwrap_err().name(), "slot_state_unread");
    }

    #[test]
    fn the_receipt_is_not_credited_while_g6_g7_is_unproved() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let receipt = look_keep(&memory, &lives, &store, run());
        assert!(!g6_g7_proved());
        let refused = stream_table(Some(&receipt), lives.lookup(TABLE), &store, false).unwrap_err();
        assert_eq!((refused, refused.name()), (TableRefusal::AwaitingProof, "awaiting_g6_g7_proof"));
        // The production entry reads the shared life table and the shared store.
        let _serial = serial();
        LIVES.install(TABLE);
        let shared = observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), &LIVES, &KEPT, run(), true);
        assert_eq!(stream_table_now(Some(&shared)).unwrap_err().name(), "awaiting_g6_g7_proof");
        // The field itself still answers the same.
        assert_eq!(field_state(Some(receipt), lives.lookup(TABLE), false), FieldState::Unreadable(AWAITING));
        // Structural refusals come first.
        assert_eq!(stream_table(None, None, &store, false).unwrap_err().name(), "slot_state_unread");
    }

    #[test]
    fn off_and_unarmed_do_zero_table_work() {
        if !counts_in_child("off_and_unarmed_do_zero_table_work") {
            return;
        }
        let _serial = serial();
        let (memory, _) = mesh();
        let capture_once = |epoch: u64| {
            capture(epoch, &mut |a: u64, b: &mut [u8]| memory.read(a, b), run())
        };
        let before = kept_copies();
        // Switch off.
        set_switch(false);
        arm(9);
        capture_once(9);
        // Switch on, readers unarmed (epoch 0, and an epoch that is not the armed one).
        set_switch(true);
        arm(0);
        capture_once(0);
        arm(9);
        capture_once(8);
        assert_eq!(kept_copies(), before);
        // Armed: exactly one 176 byte copy per receipt.
        let armed = capture_once(9);
        assert_eq!(kept_copies(), before + 1);
        assert_eq!(KEPT.get(TABLE, armed.born, armed.digest).map(|copy| copy.len), Some(176));
        set_switch(false);
        arm(11);
    }

    #[test]
    fn value_stays_small() {
        assert!(std::mem::size_of::<StreamValue>() <= 48);
    }

    #[test]
    fn fingerprints_of_the_new_sites_match_the_image_bytes_they_were_taken_from() {
        // Entry of the setter: push rbp, mov rbp,rsp, push r14.
        assert_eq!(fnv1a(&[0x55, 0x48, 0x89, 0xe5, 0x41, 0x56]), 0x82d75b35aabe3a5d);
        // The inline index bind: call rel32 with the title's displacement.
        assert_eq!(fnv1a(&[0xe8, 0x7c, 0x23, 0x23, 0x01]), 0xd5d4864d3195db6a);
    }

    // ---- row receipts: the per-producer "last row root" record (draft 7B-ROWSTREAM v2 and its recheck)

    const CONTEXT: u64 = 0x70_0000;
    const PRODUCER: u64 = 0x1234;
    const OTHER: u64 = 0x2345;
    const EPOCH: u64 = 9;
    const GENERATION: u64 = 3;

    fn gate() -> Gate {
        Gate { enabled: true, tag: EPOCH, generation: GENERATION }
    }

    /// The mesh plus an owner C whose `u64[C+0xb0]` is the table the root call takes.
    fn row_memory() -> Memory {
        let (mut memory, _) = mesh();
        let mut owner = [0u8; 0xc0];
        owner[0xb0..0xb8].copy_from_slice(&TABLE.to_le_bytes());
        put(&mut memory, CONTEXT, &owner);
        memory
    }

    fn set_owner_table(memory: &mut Memory, table: u64) {
        let mut owner = [0u8; 0xc0];
        owner[0xb0..0xb8].copy_from_slice(&table.to_le_bytes());
        put(memory, CONTEXT, &owner);
    }

    fn key() -> RowKey {
        RowKey { encoder: 0x11, owner: CONTEXT, slot: 1, row: 0x33, part: 0x44 }
    }

    fn call() -> RowCall {
        RowCall { key: key(), root: ROOT, mask: MASK }
    }

    struct Rig<const L: usize> {
        last: RowLast<L>,
        kept: Kept<8>,
        lives: Lives<8>,
    }

    impl<const L: usize> Rig<L> {
        fn new() -> Self {
            let rig = Self { last: RowLast::new(), kept: Kept::new(), lives: Lives::new() };
            rig.lives.install(TABLE);
            rig
        }

        fn root_at(&self, memory: &Memory, producer: u64, epoch: u64, generation: u64, call: Option<RowCall>, between: impl FnMut()) {
            row_root_with(
                &self.last, &self.kept, &self.lives, epoch, generation, Some(producer), call,
                &mut |a: u64, b: &mut [u8]| memory.read(a, b), GLOBAL, between,
            );
        }

        fn root(&self, memory: &Memory, producer: u64) {
            self.root_at(memory, producer, EPOCH, GENERATION, Some(call()), || {});
        }

        fn take_as(&self, memory: &Memory, producer: u64, key: RowKey, gate: Gate, proved: bool) -> Result<StreamTable, TableRefusal> {
            take_with(
                &self.last, &self.kept, &self.lives, gate, producer, key,
                &mut |a: u64, b: &mut [u8]| memory.read(a, b), proved,
            )
        }

        fn take(&self, memory: &Memory, proved: bool) -> Result<StreamTable, TableRefusal> {
            self.take_as(memory, PRODUCER, key(), gate(), proved)
        }
    }

    fn name(result: Result<StreamTable, TableRefusal>) -> &'static str {
        result.map(|_| "ok").unwrap_or_else(TableRefusal::name)
    }

    #[test]
    fn a_row_record_is_128_bytes_and_the_store_is_8_kib() {
        assert_eq!(std::mem::size_of::<RowSlot>(), 128);
        assert_eq!(std::mem::size_of::<RowLast<ROW_SLOTS>>(), 8192);
    }

    // (1) put then take gives the table through stream_table
    #[test]
    fn a_row_put_then_take_gives_the_table_through_stream_table() {
        let _serial = serial();
        let (_, table) = mesh();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        rig.root(&memory, PRODUCER);
        assert_eq!(name(rig.take(&memory, false)), "awaiting_g6_g7_proof");
        // With the proof injected, the kept bytes come back, and only for the taking producer's own record.
        rig.root(&memory, PRODUCER);
        let taken = rig.take(&memory, true).expect("proved");
        assert_eq!((taken.source(), taken.born(), taken.bytes()), (TABLE, 1, &table));
        assert!(taken.compare(&table).is_ok());
    }

    // (2) a second root call before the take
    #[test]
    fn a_second_root_call_before_the_take_is_slot_binding_unproven() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        rig.root(&memory, PRODUCER);
        rig.root(&memory, PRODUCER);
        assert_eq!(rig.last.peek(PRODUCER).map(|peek| peek.0), Some(RowState::Second));
        assert_eq!(name(rig.take(&memory, true)), "slot_binding_unproven");
        // The next root call and its take join again.
        rig.root(&memory, PRODUCER);
        assert_eq!(rig.last.peek(PRODUCER).map(|peek| peek.0), Some(RowState::Fresh));
        assert!(rig.take(&memory, true).is_ok());
    }

    // (3) a second take
    #[test]
    fn a_second_take_is_slot_state_unread() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        rig.root(&memory, PRODUCER);
        assert!(rig.take(&memory, true).is_ok());
        assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
        assert_eq!(name(rig.take(&memory, false)), "slot_state_unread");
    }

    // (4) a mismatch of each key word
    #[test]
    fn a_mismatch_of_each_key_word_is_slot_binding_unproven() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        let wrong = [
            RowKey { encoder: 0x12, ..key() },
            RowKey { owner: CONTEXT + 0x100, ..key() },
            RowKey { slot: 3, ..key() },
            RowKey { row: 0x53, ..key() },
            RowKey { part: 0x54, ..key() },
        ];
        for bad in wrong {
            rig.root(&memory, PRODUCER);
            assert_eq!(name(rig.take_as(&memory, PRODUCER, bad, gate(), true)), "slot_binding_unproven", "{bad:?}");
            // The mismatch consumed the record: the right key no longer finds it.
            assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
        }
        rig.root(&memory, PRODUCER);
        assert!(rig.take(&memory, true).is_ok());
    }

    // (5) missing, other producer, rearmed tag
    #[test]
    fn a_missing_other_or_rearmed_record_is_slot_state_unread() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
        rig.root(&memory, PRODUCER);
        assert_eq!(name(rig.take_as(&memory, OTHER, key(), gate(), true)), "slot_state_unread");
        let rearmed = Gate { tag: EPOCH + 1, ..gate() };
        assert_eq!(name(rig.take_as(&memory, PRODUCER, key(), rearmed, true)), "slot_state_unread");
        let off = Gate { enabled: false, ..gate() };
        assert_eq!(name(rig.take_as(&memory, PRODUCER, key(), off, true)), "slot_state_unread");
        let untagged = Gate { tag: 0, ..gate() };
        assert_eq!(name(rig.take_as(&memory, PRODUCER, key(), untagged, true)), "slot_state_unread");
        // Each of those consumed the record it found; a control on a fresh one is credited.
        rig.root(&memory, PRODUCER);
        assert!(rig.take(&memory, true).is_ok());
    }

    // (6) a row whose frame is not proven invalidates an unconsumed record
    #[test]
    fn a_row_join_error_invalidates_an_unconsumed_record() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        rig.root(&memory, PRODUCER);
        assert_eq!(rig.last.peek(PRODUCER).map(|peek| peek.0), Some(RowState::Fresh));
        rig.root_at(&memory, PRODUCER, EPOCH, GENERATION, None, || {});
        assert_eq!(rig.last.peek(PRODUCER).map(|peek| peek.0), Some(RowState::Consumed));
        assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
        // With no record yet, an unproven row stores nothing and claims nothing.
        let empty = Rig::<8>::new();
        empty.root_at(&memory, PRODUCER, EPOCH, GENERATION, None, || {});
        assert!(empty.last.peek(PRODUCER).is_none());
    }

    // (7) a sequence held odd
    #[test]
    fn a_sequence_word_held_odd_is_slot_state_unread() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        rig.root(&memory, PRODUCER);
        let slot = rig.last.find(PRODUCER).expect("claimed");
        let even = slot.seq.load(Relaxed);
        slot.seq.store(even + 1, Relaxed);
        assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
        // The odd word stays: the take did not write it, and a writer cannot take it either.
        assert_eq!(slot.seq.load(Relaxed), even + 1);
        slot.seq.store(even, Relaxed);
        assert!(rig.take(&memory, true).is_ok());
    }

    // (8) the row store re-put with different bytes
    #[test]
    fn a_strict_re_put_with_different_bytes_marks_unstable_and_keeps_the_old_bytes() {
        let store = Kept::<8>::new();
        let first = [0x11u8; TABLE_BYTES];
        let second = [0x22u8; TABLE_BYTES];
        assert!(store.put_strict(TABLE, 1, 7, true, &first));
        let copy = store.get(TABLE, 1, 7).unwrap();
        assert_eq!((copy.bytes, copy.stable), (first, true));
        assert!(store.put_strict(TABLE, 1, 7, true, &first));
        assert_eq!(store.get(TABLE, 1, 7).map(|copy| (copy.bytes, copy.stable)), Some((first, true)));
        assert!(store.put_strict(TABLE, 1, 7, true, &second));
        let copy = store.get(TABLE, 1, 7).unwrap();
        assert_eq!((copy.bytes, copy.stable), (first, false), "old bytes kept, marked unstable");
        // A different length counts as different bytes too.
        let fresh = Kept::<8>::new();
        assert!(fresh.put_strict(TABLE, 1, 7, true, &first));
        assert!(fresh.put_strict(TABLE, 1, 7, true, &first[..100]));
        assert_eq!(fresh.get(TABLE, 1, 7).map(|copy| (copy.bytes, copy.stable)), Some((first, false)));
        // The walk's put keeps its code path: it overwrites.
        let walk = Kept::<8>::new();
        assert!(walk.put(TABLE, 1, 7, true, &first));
        assert!(walk.put(TABLE, 1, 7, true, &second));
        assert_eq!(walk.get(TABLE, 1, 7).map(|copy| copy.bytes), Some(second));
    }

    // (9) the order of the refusals
    #[test]
    fn the_refusals_keep_their_order_and_awaiting_is_last() {
        let _serial = serial();
        let memory = row_memory();
        // A table with no birth since the arm: unproven, not credited.
        let unborn = Rig::<8> { last: RowLast::new(), kept: Kept::new(), lives: Lives::new() };
        unborn.root(&memory, PRODUCER);
        assert_eq!(unborn.last.peek(PRODUCER).map(|peek| peek.1), Some(Verdict::Valid));
        assert_eq!(name(unborn.take(&memory, true)), "slot_binding_unproven");
        // The context word differs from the root word: the verdict is RowTableDiffers.
        let mut other = row_memory();
        set_owner_table(&mut other, TABLE + 0x1000);
        let differs = Rig::<8>::new();
        differs.root(&other, PRODUCER);
        assert_eq!(differs.last.peek(PRODUCER).map(|peek| peek.1), Some(Verdict::RowTableDiffers));
        assert_eq!(name(differs.take(&other, true)), "slot_binding_unproven");
        // Retired after the read: unproven, ahead of the proof.
        let retired = Rig::<8>::new();
        retired.root(&memory, PRODUCER);
        retired.lives.retire(TABLE);
        assert_eq!(name(retired.take(&memory, false)), "slot_binding_unproven");
        // Unread comes before unproven: a consumed record with a wrong key is unread.
        let ordered = Rig::<8>::new();
        ordered.root(&memory, PRODUCER);
        assert_eq!(name(ordered.take(&memory, false)), "awaiting_g6_g7_proof");
        assert_eq!(name(ordered.take_as(&memory, PRODUCER, RowKey { part: 1, ..key() }, gate(), false)), "slot_state_unread");
        // Valid, live and kept: only the proof is missing, and it is the last refusal.
        let good = Rig::<8>::new();
        good.root(&memory, PRODUCER);
        assert_eq!(name(good.take(&memory, false)), "awaiting_g6_g7_proof");
        assert!(!g6_g7_rows_proved());
    }

    // (10) the walk path is byte-identical under mixed load
    #[test]
    fn a_mixed_walk_and_row_load_leaves_the_walk_unchanged() {
        let _serial = serial();
        let memory = row_memory();
        set_switch(true);
        LIVES.install(TABLE);
        let walk_sums = || -> Vec<u64> {
            (0..COUNTERS).map(|at| COUNTS.iter().map(|stripe| stripe.0[at].load(Relaxed)).sum()).collect()
        };
        let walk_once = || capture(EPOCH, &mut |a: u64, b: &mut [u8]| memory.read(a, b), run());
        // Walk only.
        arm(EPOCH);
        let alone: Vec<Receipt> = (0..3).map(|_| walk_once()).collect();
        let alone_sums = walk_sums();
        let alone_copy = KEPT.get(TABLE, alone[0].born, alone[0].digest).map(|copy| (copy.bytes, copy.len, copy.stable));
        assert!(alone_copy.is_some());
        // The same walks with a row root call before each, on the same table.
        arm(EPOCH);
        let mut mixed = Vec::new();
        for _ in 0..3 {
            row_root(EPOCH, || Some(PRODUCER), || Some(call()), &mut |a: u64, b: &mut [u8]| memory.read(a, b), GLOBAL);
            mixed.push(walk_once());
        }
        assert_eq!(mixed, alone, "walk receipts, digests included");
        assert_eq!(walk_sums(), alone_sums, "walk counters");
        assert_eq!(KEPT.get(TABLE, mixed[0].born, mixed[0].digest).map(|copy| (copy.bytes, copy.len, copy.stable)), alone_copy);
        // The rows counted in their own set, and kept in their own store.
        assert_eq!(row_sum(RowCount::Hits), 3);
        assert_eq!(row_sum(RowCount::Valid), 3);
        assert_eq!(row_sum(RowCount::Puts), 3);
        assert_eq!(row_sum(RowCount::Second), 0);
        assert_eq!(walk_sums()[Count::Hits as usize], 3, "rows never bump the walk's hits");
        // Fresh, then Second, then Fresh again: the third root call is the latest one before its draw.
        let (row_peek_state, row_verdict, ..) = ROW_LAST.peek(PRODUCER).expect("record");
        assert_eq!((row_peek_state, row_verdict), (RowState::Fresh, Verdict::Valid));
        let row_digest = observe(
            &mut |a: u64, b: &mut [u8]| memory.read(a, b), &LIVES, &Kept::<8>::new(),
            Run { root: ROOT, kind: Kind::Row { context: CONTEXT }, mask: Some(MASK), renderer: GLOBAL }, false,
        ).digest;
        assert_ne!(row_digest, alone[0].digest);
        assert!(KEPT.get(TABLE, mixed[0].born, row_digest).is_none(), "a row copy never enters the walk's store");
        assert!(KEPT_ROWS.get(TABLE, mixed[0].born, row_digest).is_some());
        set_switch(false);
        arm(11);
    }

    // (11) rows skip the run-word V# decode
    #[test]
    fn rows_skip_the_run_word_decode_and_still_test_p0() {
        let high = 0x1_0000_1000u64;
        let (mut memory, table) = mesh();
        let mut owner = [0u8; 0xc0];
        owner[0xb0..0xb8].copy_from_slice(&high.to_le_bytes());
        put(&mut memory, CONTEXT, &owner);
        let mut root = [0; 0x40];
        root[..8].copy_from_slice(&high.to_le_bytes());
        root[0x20..0x28].copy_from_slice(&RECORD.to_le_bytes());
        put(&mut memory, ROOT, &root);
        put(&mut memory, high, &table);
        // The folded context word and tag, read as a V#, would be inside the compacted output.
        let mut folded = [0u8; 16];
        folded[..8].copy_from_slice(&high.to_le_bytes());
        folded[8..].copy_from_slice(&ROW_RETURN.to_le_bytes());
        let walk = Descriptor::decode(&folded);
        assert!(in_compacted(walk.base, walk.index_bytes(), COMPACTED));
        let lives = Lives::<8>::new();
        let row = Run { root: ROOT, kind: Kind::Row { context: CONTEXT }, mask: Some(MASK), renderer: GLOBAL };
        let receipt = observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), &lives, &Kept::<8>::new(), row, false);
        assert_eq!((receipt.verdict, receipt.slot0_equal), (Verdict::Valid, None));
        // P[0] inside the compacted range is still caught for a row.
        let mut inside = table;
        inside[..16].copy_from_slice(&descriptor(COMPACTED + 0x1000, 4, 12, 0x1b));
        put(&mut memory, high, &inside);
        let row = Run { root: ROOT, kind: Kind::Row { context: CONTEXT }, mask: Some(MASK), renderer: GLOBAL };
        let receipt = observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), &lives, &Kept::<8>::new(), row, false);
        assert_eq!(receipt.verdict, Verdict::Compacted);
        // The same bytes under a walk's run record are still decoded as a walk's.
        let mut run_bytes = [0; 0x20];
        run_bytes[8..24].copy_from_slice(&descriptor(COMPACTED + 0x100, 4, 12, 0x1b));
        put(&mut memory, RUN, &run_bytes);
        put(&mut memory, high, &table);
        let walk_run = Run { root: ROOT, kind: Kind::Walk { run: RUN }, mask: Some(MASK), renderer: GLOBAL };
        let receipt = observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), &lives, &Kept::<8>::new(), walk_run, false);
        assert_eq!(receipt.verdict, Verdict::Compacted);
    }

    // (15, direct API form) a draw takes; an unread, grown or indirect guard discards; the next draw still joins
    #[test]
    fn a_discard_lets_the_next_draw_join_instead_of_reading_second() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        // Draw one: root call, take.
        rig.root(&memory, PRODUCER);
        assert_eq!(name(rig.take(&memory, false)), "awaiting_g6_g7_proof");
        // Draw two ends with no receipt: root call, then the guard discards.
        rig.root(&memory, PRODUCER);
        assert!(rig.last.retire(PRODUCER, || {}));
        // Draw three still joins: its root call finds a Consumed record, so it is Fresh, not Second.
        rig.root(&memory, PRODUCER);
        assert_eq!(rig.last.peek(PRODUCER).map(|peek| peek.0), Some(RowState::Fresh));
        assert_eq!(name(rig.take(&memory, false)), "awaiting_g6_g7_proof");
        // Without the discard the lost draw poisons the next one.
        rig.root(&memory, PRODUCER);
        rig.root(&memory, PRODUCER);
        assert_eq!(name(rig.take(&memory, false)), "slot_binding_unproven");
    }

    #[test]
    fn the_production_discard_counts_for_the_armed_epoch_only() {
        let _serial = serial();
        set_switch(true);
        arm(EPOCH);
        ROW_LAST.put(PRODUCER, EPOCH, ROW_GEN.load(Acquire), key(), &Receipt::new(Verdict::Valid), || {});
        assert_eq!(ROW_LAST.peek(PRODUCER).map(|peek| peek.0), Some(RowState::Fresh));
        discard_row_stream(PRODUCER);
        assert_eq!(row_sum(RowCount::Discards), 1);
        assert_eq!(ROW_LAST.peek(PRODUCER).map(|peek| peek.0), Some(RowState::Consumed));
        discard_row_stream(OTHER);
        assert_eq!(row_sum(RowCount::Discards), 1, "no record, nothing to discard");
        set_switch(false);
        arm(11);
    }

    // Recheck fix 1: the take re-reads u64[C+0xb0]
    #[test]
    fn a_stale_fresh_record_after_a_silent_root_call_refuses_by_the_owner_table_word() {
        let _serial = serial();
        let mut memory = row_memory();
        let rig = Rig::<8>::new();
        rig.root(&memory, PRODUCER);
        // The next root call of the row never wrote a record (its frame check failed to put and to invalidate,
        // or the switch was cycled), but the setter rewrote C+0xb0. Same key, same record, other table now.
        set_owner_table(&mut memory, TABLE + 0x2000);
        assert_eq!(name(rig.take(&memory, true)), "slot_binding_unproven");
        // The record was consumed by that refusal.
        assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
        // Control: the word unchanged is credited. A read that fails is unread, not credited.
        set_owner_table(&mut memory, TABLE);
        rig.root(&memory, PRODUCER);
        assert!(rig.take(&memory, true).is_ok());
        rig.root(&memory, PRODUCER);
        memory.0.remove(&CONTEXT);
        assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
    }

    // Recheck fix 2: the row generation
    #[test]
    fn a_switch_cycled_without_an_arm_refuses_by_the_row_generation() {
        let _serial = serial();
        let memory = row_memory();
        set_switch(true);
        arm(EPOCH);
        LIVES.install(TABLE);
        let at = |read: &Memory| {
            row_root(EPOCH, || Some(PRODUCER), || Some(call()), &mut |a: u64, b: &mut [u8]| read.read(a, b), GLOBAL);
            ROW_LAST.peek(PRODUCER)
        };
        let written = ROW_GEN.load(Acquire);
        assert_eq!(at(&memory).map(|peek| peek.0), Some(RowState::Fresh));
        let now = |generation| Gate { enabled: enabled(), tag: TAG.load(Acquire), generation };
        let take = |generation| take_with(
            &ROW_LAST, &KEPT_ROWS, &LIVES, now(generation), PRODUCER, key(),
            &mut |a: u64, b: &mut [u8]| memory.read(a, b), false,
        );
        // Control: the generation of the write, switch still on, tag unchanged: the record is credited as far as
        // the proof allows.
        assert_eq!(name(take(written)), "awaiting_g6_g7_proof");
        assert_eq!(at(&memory).map(|peek| peek.0), Some(RowState::Fresh));
        // Off and on with no arm: the tag and the switch read the same as before, only the generation moved.
        set_switch(false);
        set_switch(true);
        assert_eq!(TAG.load(Acquire), EPOCH);
        assert_ne!(ROW_GEN.load(Acquire), written);
        assert_eq!(name(take(ROW_GEN.load(Acquire))), "slot_state_unread");
        // An arm moves it too, and a record is also not taken while the switch is off.
        let armed = ROW_GEN.load(Acquire);
        arm(EPOCH);
        assert_ne!(ROW_GEN.load(Acquire), armed);
        set_switch(false);
        assert_eq!(name(take_row_stream(PRODUCER, 0x11, CONTEXT, 1, 0x33, 0x44)), "slot_state_unread");
        arm(11);
    }

    // Recheck fix 3, first race: a reclaimer finds the slot while its owner holds it
    #[test]
    fn a_reclaimer_cannot_write_into_a_slot_its_owner_holds() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<1>::new();
        rig.root(&memory, PRODUCER);
        assert!(rig.take(&memory, false).is_err());
        rig.root(&memory, PRODUCER);
        let slot = rig.last.find(PRODUCER).expect("claimed");
        let before = slot.load();
        // The owner is mid-write: the sequence word is odd.
        let even = slot.seq.load(Relaxed);
        slot.seq.store(even + 1, Relaxed);
        rig.root_at(&memory, OTHER, EPOCH + 1, GENERATION, Some(call()), || {});
        assert_eq!(slot.producer.load(Relaxed), PRODUCER, "the reclaimer did not take the slot");
        assert_eq!(slot.seq.load(Relaxed), even + 1, "nor touch its sequence word");
        // The owner finishes untouched.
        slot.seq.store(even, Relaxed);
        assert_eq!(slot.load(), before);
        assert!(rig.take(&memory, false).is_err());
    }

    // Recheck fix 3, second race: the slot is reclaimed between the owner finding it and holding it
    #[test]
    fn a_racing_reclaim_cannot_mix_producers() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<1>::new();
        rig.root_at(&memory, PRODUCER, EPOCH, GENERATION, Some(call()), || {});
        // The owner's next put finds its slot; before it holds it, another producer reclaims the slot (a newer
        // epoch) and writes its own record.
        let theirs = Gate { tag: EPOCH + 1, ..gate() };
        let mut raced = false;
        rig.root_at(&memory, PRODUCER, EPOCH, GENERATION, Some(call()), || {
            if !raced {
                raced = true;
                rig.root_at(&memory, OTHER, EPOCH + 1, GENERATION, Some(call()), || {});
            }
        });
        assert!(raced);
        let slot = rig.last.find(OTHER).expect("the reclaimer owns the slot");
        assert!(rig.last.find(PRODUCER).is_none(), "the first owner's late write did not land in it");
        // The reclaimer's record is whole: its own epoch, its own words.
        assert_eq!(slot.load().epoch, EPOCH + 1);
        assert_eq!(name(rig.take_as(&memory, OTHER, key(), theirs, false)), "awaiting_g6_g7_proof");
        // The old owner finds nothing and is never credited with the other's table.
        assert_eq!(name(rig.take(&memory, true)), "slot_state_unread");
    }

    // The take consumes by compare-exchange of the version it read: it is not credited if a writer got in
    #[test]
    fn a_take_a_writer_got_in_front_of_is_not_credited() {
        let _serial = serial();
        let memory = row_memory();
        let rig = Rig::<8>::new();
        rig.root(&memory, PRODUCER);
        let slot = rig.last.find(PRODUCER).expect("claimed");
        let (seq, owner, _) = slot.snapshot().expect("stable");
        // A writer (another put of this producer) completes after the read and before the consume.
        rig.root(&memory, PRODUCER);
        assert!(!rig.last.consume(slot, seq, owner));
    }

    #[test]
    fn row_counters_are_their_own_set_and_print_their_own_line() {
        let _serial = serial();
        set_switch(true);
        arm(EPOCH);
        assert_eq!(ROW_NAMES.len(), ROW_COUNTERS);
        for expected in ["row_hits", "row_valid", "row_table_differs", "row_pre_arm", "row_second", "row_mismatch",
            "row_consumed", "row_missing", "row_slot_drops", "g6r1_admitted", "g6r1_plain_diff", "g6r1_root0_diff"] {
            assert!(ROW_NAMES.contains(&expected), "{expected}");
        }
        assert!(ROW_NAMES.iter().all(|name| !NAMES.contains(name)), "no name shared with the walk's set");
        row_bump(EPOCH, RowCount::Hits);
        row_bump(EPOCH + 1, RowCount::Hits);
        row_bump(0, RowCount::Hits);
        assert_eq!(row_sum(RowCount::Hits), 1);
        let walk_hits: u64 = COUNTS.iter().map(|stripe| stripe.0[Count::Hits as usize].load(Relaxed)).sum();
        assert_eq!(walk_hits, 0);
        let mut out = String::new();
        render(&mut out, "T", EPOCH);
        let line = out.lines().find(|line| line.starts_with("NPASS STREAM_ROWS ")).expect("row line");
        assert!(line.contains(" row_hits=1 ") && line.ends_with("g6r1_state=undecided"), "{line}");
        arm(EPOCH + 1);
        assert_eq!(row_sum(RowCount::Hits), 0);
        set_switch(false);
        arm(11);
    }

    #[test]
    fn g6r1_counts_only_the_admitted_chain_and_never_reads_zero_by_default() {
        let _serial = serial();
        set_switch(true);
        arm(EPOCH);
        const ITEM: u64 = 0x80_0000;
        const GEO: u64 = 0x81_0000;
        const SET: u64 = 0x82_0000;
        let mut memory = Memory(HashMap::new());
        let word = |value: u64| value.to_le_bytes().to_vec();
        let mut item = vec![0u8; 0x40];
        item[0x20..0x28].copy_from_slice(&GEO.to_le_bytes());
        put(&mut memory, ITEM, &item);
        let mut geo = vec![0u8; 0x78];
        geo[0x70..0x78].copy_from_slice(&SET.to_le_bytes());
        put(&mut memory, GEO, &geo);
        let mut set = vec![0u8; 0x298];
        set[0x290..0x298].copy_from_slice(&TABLE.to_le_bytes());
        put(&mut memory, SET, &set);
        let note = |chain: InitChain, item: u64, rax: u64, memory: &Memory| {
            note_row_init(EPOCH, PRODUCER, chain, &mut |a: u64, b: &mut [u8]| memory.read(a, b), item, rax)
        };
        let state = || {
            let mut out = String::new();
            render_rows(&mut out, "T");
            out
        };
        // Nothing admitted: undecided, never zero violations.
        assert!(state().trim_end().ends_with("g6r1_state=undecided"));
        note(InitChain { leaf: 0xabc16c, frame: 0xabc4c4, outer: 0x1 }, ITEM, TABLE, &memory);
        note(InitChain { leaf: 0xa23303, frame: 0xabc4c4, outer: 0xab5952 }, ITEM, TABLE, &memory);
        assert_eq!((row_sum(RowCount::G6r1Admitted), row_sum(RowCount::G6r1Unadmitted)), (0, 2));
        assert!(state().trim_end().ends_with("g6r1_state=undecided"));
        // Admitted, equal: clean. Admitted, different: a violation.
        note(ROW_INIT_CHAIN, ITEM, TABLE, &memory);
        assert_eq!((row_sum(RowCount::G6r1Admitted), row_sum(RowCount::G6r1PlainDiff)), (1, 0));
        // No root word compare was done yet: admitted alone never reads clean.
        assert_eq!(row_sum(RowCount::G6r1Root0Compared), 0);
        assert!(state().trim_end().ends_with("g6r1_state=undecided"), "{}", state());
        note(ROW_INIT_CHAIN, ITEM, TABLE + 8, &memory);
        assert_eq!(row_sum(RowCount::G6r1PlainDiff), 1);
        assert!(state().trim_end().ends_with("g6r1_state=violations"));
        assert!(state().contains(" g6r1_root0_compared=0 "), "{}", state());
        // Unreadable chain: counted apart, and it keeps the state undecided.
        arm(EPOCH);
        note(ROW_INIT_CHAIN, ITEM + 0x1000, TABLE, &memory);
        assert_eq!((row_sum(RowCount::G6r1Admitted), row_sum(RowCount::G6r1PlainUnread)), (1, 1));
        assert!(state().trim_end().ends_with("g6r1_state=undecided"));
        // A buffered row is counted apart and compares nothing.
        item[0x38..0x40].copy_from_slice(&word(0x1000));
        put(&mut memory, ITEM, &item);
        note(ROW_INIT_CHAIN, ITEM, 0x77, &memory);
        assert_eq!((row_sum(RowCount::G6r1Buffered), row_sum(RowCount::G6r1PlainDiff)), (1, 0));
        // The word kept for the next root call: RAX at +9f812d against root[0] there.
        arm(EPOCH);
        let rows = row_memory();
        LIVES.install(TABLE);
        note(ROW_INIT_CHAIN, ITEM, TABLE + 8, &memory);
        row_root(EPOCH, || Some(PRODUCER), || Some(call()), &mut |a: u64, b: &mut [u8]| rows.read(a, b), GLOBAL);
        assert_eq!(row_sum(RowCount::G6r1Root0Diff), 1, "RAX was not the root word of that row's root call");
        assert_eq!(row_sum(RowCount::G6r1Root0Compared), 1);
        // It is compared once: the next root call has no word to compare.
        row_root(EPOCH, || Some(PRODUCER), || Some(call()), &mut |a: u64, b: &mut [u8]| rows.read(a, b), GLOBAL);
        assert_eq!((row_sum(RowCount::G6r1Root0Diff), row_sum(RowCount::G6r1Root0Compared)), (1, 1));
        // Clean needs admitted > 0, a compare done, and no violation.
        arm(EPOCH);
        note(ROW_INIT_CHAIN, ITEM, TABLE, &memory);
        assert!(state().trim_end().ends_with("g6r1_state=undecided"), "admitted, not compared: {}", state());
        row_root(EPOCH, || Some(PRODUCER), || Some(call()), &mut |a: u64, b: &mut [u8]| rows.read(a, b), GLOBAL);
        assert_eq!((row_sum(RowCount::G6r1Root0Compared), row_sum(RowCount::G6r1Root0Diff)), (1, 0));
        assert!(state().trim_end().ends_with("g6r1_state=clean"), "{}", state());
        // Compared with nothing admitted: undecided.
        arm(EPOCH);
        note(ROW_INIT_CHAIN, ITEM, TABLE, &memory);
        arm(EPOCH);
        row_root(EPOCH, || Some(PRODUCER), || Some(call()), &mut |a: u64, b: &mut [u8]| rows.read(a, b), GLOBAL);
        assert_eq!(row_sum(RowCount::G6r1Root0Compared), 1);
        assert!(state().trim_end().ends_with("g6r1_state=undecided"), "{}", state());
        set_switch(false);
        arm(11);
    }

    fn proof_gate(tag: u64, generation: u64, mapping: u64) -> ProofGate {
        ProofGate { tag, generation, mapping }
    }

    #[test]
    fn a_walk_proof_credits_only_a_later_armed_clean_window_under_its_mapping() {
        let latch = ProofLatch::new();
        let gate = proof_gate(6, 11, 3);
        assert_eq!(latch.refusal(gate), Some("proof_report_unseen"));
        latch.arm(6);
        // Undecided and violating reports never credit.
        latch.note(5, ProofOutcome::Unavailable, 10, 3);
        assert_eq!(latch.refusal(gate), Some("proof_report_unavailable"));
        latch.note(5, ProofOutcome::Proved, 10, 3);
        assert_eq!(latch.refusal(gate), None);
        // The report's own window, an arm not after it, another mapping, an unarmed lane, a live break.
        assert_eq!(latch.refusal(proof_gate(5, 11, 3)), Some("proof_window_not_earlier"));
        assert_eq!(latch.refusal(proof_gate(6, 10, 3)), Some("proof_window_not_earlier"));
        assert_eq!(latch.refusal(proof_gate(0, 11, 3)), Some("proof_window_not_earlier"));
        assert_eq!(latch.refusal(proof_gate(6, 11, 4)), Some("proof_mapping_changed"));
        assert_eq!(latch.refusal(proof_gate(7, 12, 3)), Some("proof_lane_unarmed"));
        latch.breaks(7);
        assert_eq!(latch.refusal(gate), None, "a break of another window does not refuse this one");
        latch.breaks(6);
        assert_eq!(latch.refusal(gate), Some("proof_live_violation_or_hole"));
        // A violation under a mapping is never cleared by a later proved report under it.
        let latch = ProofLatch::new();
        latch.arm(8);
        latch.note(5, ProofOutcome::Violations, 10, 3);
        assert_eq!(latch.refusal(proof_gate(8, 13, 3)), Some("proof_violations_under_mapping"));
        latch.note(7, ProofOutcome::Proved, 12, 3);
        assert_eq!(latch.refusal(proof_gate(8, 13, 3)), Some("proof_violations_under_mapping"));
        latch.note(7, ProofOutcome::Proved, 12, 4);
        assert_eq!(latch.refusal(proof_gate(8, 13, 4)), None);
    }

    #[test]
    fn a_valid_receipt_is_credited_only_through_a_holding_walk_proof() {
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        let store = Kept::<8>::new();
        lives.install(TABLE);
        let receipt = look_keep(&memory, &lives, &store, run());
        let latch = ProofLatch::new();
        latch.arm(6);
        latch.note(5, ProofOutcome::Proved, 10, 3);
        let credit = |gate| stream_table(Some(&receipt), lives.lookup(TABLE), &store, latch.refusal(gate).is_none());
        let table = credit(proof_gate(6, 11, 3)).expect("proved walk, valid kept receipt");
        assert_eq!(table.source(), TABLE);
        // The table is the receipt's own read, not the proof's.
        assert!(table.compare(&store.get(TABLE, receipt.born, receipt.digest).unwrap().bytes).is_ok());
        assert_eq!(credit(proof_gate(5, 11, 3)).unwrap_err(), TableRefusal::AwaitingProof);
        // The proof never lifts a structural refusal.
        lives.retire(TABLE);
        assert_eq!(credit(proof_gate(6, 11, 3)).unwrap_err(), TableRefusal::BindingUnproven);
    }

    #[test]
    fn rows_stay_unproved_without_a_row_index_bind_population() {
        let _serial = serial();
        set_switch(true);
        arm(EPOCH);
        assert_eq!(row_refusal(), Some("g6r1_undecided"));
        row_bump(EPOCH, RowCount::G6r1Admitted);
        row_bump(EPOCH, RowCount::G6r1Root0Compared);
        assert_eq!(g6r1_state(), "clean");
        // G6r-1 clean alone is not the row proof: G7r has nothing that observes the row draw's index bind.
        assert_eq!(row_refusal(), Some("g7r_row_index_bind_unobserved"));
        assert!(!g6_g7_rows_proved());
        row_bump(EPOCH, RowCount::G6r1PlainDiff);
        assert_eq!(row_refusal(), Some("g6r1_violations"));
        let mut out = String::new();
        render(&mut out, "T", EPOCH);
        let line = out.lines().find(|line| line.starts_with("NPASS STREAM_PROOF ")).expect("proof line");
        assert!(line.ends_with(" rows=refused rows_reason=g6r1_violations"), "{line}");
        assert!(line.contains(" walk=refused walk_reason="), "{line}");
        set_switch(false);
        arm(11);
    }

    #[test]
    fn a_live_break_is_read_back_only_for_its_own_epoch() {
        let latch = ProofLatch::new();
        // Negative: nothing marked, and epoch 0 never reads as broken.
        assert!(!latch.broke(6) && !latch.broke(0));
        latch.breaks(0);
        assert!(!latch.broke(0));
        // Positive: the marked window reads broken; another window does not.
        latch.breaks(6);
        assert!(latch.broke(6) && !latch.broke(7));
        latch.breaks(7);
        assert!(latch.broke(7) && !latch.broke(6));
    }
}
