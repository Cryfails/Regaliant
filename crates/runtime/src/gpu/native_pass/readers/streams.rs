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
//! counters of the proof lane print zero violations. Nothing here reads a
//! command word, a register of the port, or the shader binary store.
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

const NOT_RECEIVED: TraceId = TraceId { reason: "no_stream_receipt", next_rva: ROOT_CALL };
const AWAITING: TraceId = TraceId { reason: "awaiting_g6_g7_proof", next_rva: 0x9f812d };

// ---------------------------------------------------------------- switch

static SWITCH: AtomicU32 = AtomicU32::new(0);

/// Changes only between windows (the control thread holds the window lock).
pub(in crate::gpu::native_pass) fn set_switch(on: bool) {
    SWITCH.store(u32::from(on), Relaxed);
}

pub(super) fn enabled() -> bool {
    SWITCH.load(Relaxed) != 0
}

/// The two optional sites of this switch start disabled and come on with it.
pub(super) fn wants(rva: u64) -> bool {
    (rva == RETIRE_SITE || rva == BIND_SITE) && enabled()
}

/// The proof lane's G6 and G7 counters have no zero-violation print in this
/// tree. The integration replaces this with the joined counter result.
pub(super) fn g6_g7_proved() -> bool {
    false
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

impl Receipt {
    fn new(verdict: Verdict) -> Self {
        Self {
            table: 0, digest: 0, index: Descriptor::default(), position: Descriptor::default(),
            vertices: None, slot0_equal: None, optional_bits: 0, born: 0, seq: 0, verdict, bind: None,
        }
    }
}

pub(super) struct Run {
    /// The root array address (`RSI` at the setter).
    pub(super) root: u64,
    /// The state run record `S = R15 + RBX`.
    pub(super) run: u64,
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
    if read(run.run.wrapping_add(8), &mut run_words).is_none() {
        return receipt;
    }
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
    receipt.slot0_equal = Some(raw[..DESCRIPTOR_BYTES] == run_words);
    let Some(mask) = run.mask else {
        receipt.verdict = Verdict::Bit6Unreadable;
        return receipt;
    };
    receipt.optional_bits = mask & OPTIONAL_MASK;
    if mask & !OPTIONAL_MASK != STATIC_MASK {
        receipt.verdict = Verdict::OtherShape;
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
        let walk = Descriptor::decode(&run_words);
        if in_compacted(walk.base, walk.index_bytes(), compacted)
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
        if kept.put(table, receipt.born, receipt.digest, stable, &raw) {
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
    TAG.store(0, Release);
    for stripe in &COUNTS {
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
        Run { root: ROOT, run: RUN, mask: Some(MASK), renderer: GLOBAL }
    }

    fn look(memory: &Memory, lives: &Lives<8>, run: Run) -> Receipt {
        observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), lives, &Kept::<8>::new(), run, false)
    }

    fn look_keep(memory: &Memory, lives: &Lives<8>, kept: &Kept<8>, run: Run) -> Receipt {
        observe(&mut |a: u64, b: &mut [u8]| memory.read(a, b), lives, kept, run, true)
    }

    /// The statics (switch, tag, work counter) are shared by the tests that arm them.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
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
        assert!(out.trim_end().ends_with("unknown_vs=unavailable init_join=unavailable"));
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

    #[test]
    fn a_dropped_put_is_not_counted_as_a_copy() {
        let _serial = serial();
        let (memory, _) = mesh();
        let lives = Lives::<8>::new();
        let busy = Kept::<1>::new();
        busy.slots[0].seq.store(1, Relaxed);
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
}
