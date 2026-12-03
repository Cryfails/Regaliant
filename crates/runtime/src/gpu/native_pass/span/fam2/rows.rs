//! Row marker for the second family.
//!
//! Diagnostic only. The old core still draws every row. A marker hook sits
//! just before each call of the per-row issue function at +0xaba900. It
//! records the command cursor at that call, so each decoded draw of a span can
//! be attributed to the row that issued it. The marker patches only the plain
//! register moves that set up the call. It is gated by the `fam2_rows` arm
//! control and by the consumer's own span being open.
//!
//! Storage is preallocated when the control is first armed. A title thread
//! claims one block per span with a bounded probe, writes marks into it with
//! plain atomic stores, and never takes a lock, waits or allocates. A full
//! pool or a full block drops and counts, and a span with any dropped mark
//! stays unresolved.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

use super::{Join, Span};
use crate::mem::copy_checked_walk;

// ---------------------------------------------------------------------------
// Sites. One marker before each call of +0xaba900 in the two consumers.

pub(crate) struct RowSite {
    pub(crate) rva: u64,
    /// Bytes the hook displaces: whole instructions, no branch.
    pub(crate) len: usize,
    /// Bytes fingerprinted: the displaced ones, then the rest up to and
    /// including the call.
    pub(crate) fp_len: usize,
    pub(crate) hash: u64,
    pub(crate) consumer: u32,
}

/// Consumer 0 has one call a row. Consumer 1 has two calls in a row when its
/// depth preset flag is set (the first call, then the second) and only the
/// second call otherwise. So a consumer 1 row ends at the second call.
pub(crate) const ROW_SITES: [RowSite; 3] = [
    RowSite { rva: 0xab5873, len: 6, fp_len: 11, hash: 0xd1053cdd6f9f0274, consumer: 0 },
    RowSite { rva: 0xab5db4, len: 6, fp_len: 13, hash: 0x582fda2a4b7cc28d, consumer: 1 },
    RowSite { rva: 0xab5dd7, len: 6, fp_len: 13, hash: 0x06cc973b4015a8fa, consumer: 1 },
];
pub(crate) fn hook_spec(index: usize) -> crate::patch::GatedHook {
    let site = &ROW_SITES[index];
    crate::patch::GatedHook {
        rva: site.rva, len: site.len,
        handler: crate::patch::GatedHandler::Registers(row_hook), arg: index as u32,
        gate: Some((gate_address(), u32::MAX)), timing: None,
    }
}

const ROW_CALL_TARGET: u64 = 0xaba900;
const SITE_MASK: u32 = 3;

/// The instruction-boundary check, apart from the patcher's own. The bytes
/// must decode to whole instructions that end exactly at the displaced length,
/// the displaced ones must be plain, and the last one must be the near call of
/// the per-row issue function.
pub(crate) fn shape_ok(site: &RowSite, code: &[u8]) -> bool {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic};

    if code.len() != site.fp_len {
        return false;
    }
    let mut decoder = Decoder::with_ip(64, code, site.rva, DecoderOptions::NONE);
    let mut ins = Instruction::default();
    let (mut at, mut boundary) = (0usize, false);
    let mut call = None;
    while decoder.can_decode() {
        decoder.decode_out(&mut ins);
        if ins.is_invalid() {
            return false;
        }
        if at < site.len && (ins.flow_control() != FlowControl::Next || ins.is_ip_rel_memory_operand()) {
            return false;
        }
        at += ins.len();
        boundary |= at == site.len;
        call = Some(ins);
    }
    at == site.fp_len
        && boundary
        && call.is_some_and(|ins| {
            ins.mnemonic() == Mnemonic::Call
                && ins.near_branch_target() == ROW_CALL_TARGET
                && ins.next_ip() == site.rva + site.fp_len as u64
        })
}

/// Which consumers' markers may be installed. A consumer needs the entry and
/// exit hooks, and every one of its marker sites must pass its fingerprint
/// and its shape check. The count is the sites that failed their own check.
pub(crate) fn judge(entry_ok: [bool; 2], code_at: impl Fn(u64, usize) -> Option<Vec<u8>>) -> ([bool; 2], u64) {
    let mut ready = entry_ok;
    let mut refused = 0;
    for site in &ROW_SITES {
        let fine = code_at(site.rva, site.fp_len)
            .is_some_and(|code| crate::titlefix::fnv1a(&code) == site.hash && shape_ok(site, &code));
        if !fine {
            refused += 1;
            ready[site.consumer as usize] = false;
        }
    }
    (ready, refused)
}

static REFUSED: AtomicU64 = AtomicU64::new(0);
static READY: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];

pub(crate) fn admit(entry_ok: [bool; 2], code_at: impl Fn(u64, usize) -> Option<Vec<u8>>) -> [bool; 2] {
    let (ready, refused) = judge(entry_ok, code_at);
    REFUSED.fetch_add(refused, Relaxed);
    ready
}

pub(crate) fn installed(ready: [bool; 2]) {
    for (cell, ready) in READY.iter().zip(ready) {
        cell.store(ready, Release);
    }
}

pub(crate) fn patch_refused(sites: u64) {
    REFUSED.fetch_add(sites, Relaxed);
}

pub(super) fn refused() -> u64 {
    REFUSED.load(Relaxed)
}

// ---------------------------------------------------------------------------
// The arm control. The gate holds the window epoch while the control is on.

static ROWS_GATE: AtomicU32 = AtomicU32::new(0);

pub(crate) fn gate_address() -> u64 {
    ROWS_GATE.as_ptr() as u64
}

pub(in crate::gpu::native_pass) fn ready() -> bool {
    READY.iter().any(|cell| cell.load(Acquire))
}

/// Called at arm, off the title threads. Allocates the pool on first use.
pub(in crate::gpu::native_pass) fn arm(epoch: u64, on: bool) {
    if on && ready() {
        POOL.get_or_init(|| Pool::new(BLOCKS));
        ROWS_GATE.store(epoch as u32, Relaxed);
    } else {
        ROWS_GATE.store(0, Relaxed);
    }
}

pub(in crate::gpu::native_pass) fn stop() {
    ROWS_GATE.store(0, Relaxed);
}

pub(in crate::gpu::native_pass) fn end(epoch: u64) {
    if ROWS_GATE.load(Relaxed) == epoch as u32 {
        let _ = ROWS_GATE.compare_exchange(epoch as u32, 0, Relaxed, Relaxed);
    }
}

/// The gate value for a span of this window and consumer, or 0 when marks are
/// not collected for it.
pub(super) fn gate_for(epoch: u64, consumer: u8) -> u32 {
    let gate = ROWS_GATE.load(Relaxed);
    if gate != 0 && gate == epoch as u32 && POOL.get().is_some() && READY[consumer as usize & 1].load(Acquire) {
        gate
    } else {
        0
    }
}

pub(super) fn gate_now() -> u32 {
    ROWS_GATE.load(Relaxed)
}

// ---------------------------------------------------------------------------
// Blocks. One per span while rows are on.

/// Marks a span can keep. A longer list drops the rest and stays unresolved.
pub(super) const MARK_CAP: usize = 256;
const BLOCKS: usize = 2304;
const PROBES: usize = 16;
const NO_BLOCK: u32 = u32::MAX;
// A mark is (offset from the span start << 2) | site, so offsets stay below 2^30.
const OFFSET_LIMIT: u64 = 1 << 30;

pub(super) struct Block {
    state: AtomicU32,
    lease: AtomicU32,
    begin: AtomicU64,
    count: AtomicU32,
    dropped: AtomicU32,
    marks: [AtomicU32; MARK_CAP],
    // Index 0 counts decoded draws before the first mark. Index k + 1 counts
    // the draws of mark k.
    tally: [AtomicU64; MARK_CAP + 1],
}

impl Block {
    fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            lease: AtomicU32::new(0),
            begin: AtomicU64::new(0),
            count: AtomicU32::new(0),
            dropped: AtomicU32::new(0),
            marks: std::array::from_fn(|_| AtomicU32::new(0)),
            tally: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

pub(super) struct Pool {
    blocks: Box<[Block]>,
    next: AtomicU32,
}

impl Pool {
    fn new(blocks: usize) -> Self {
        Self { blocks: (0..blocks).map(|_| Block::new()).collect(), next: AtomicU32::new(0) }
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

pub(in crate::gpu::native_pass) fn memory_usage() -> super::super::super::memory::Usage {
    POOL.get().map_or_else(Default::default, |pool| {
        let entries = pool.blocks.iter().map(|block| block.count.load(Relaxed) as usize).sum();
        super::super::super::memory::Usage::new(entries, size_of_val(&*pool.blocks))
    })
}

/// The right to one block. Dropping it frees the block.
pub(super) struct Lease {
    pool: &'static Pool,
    index: u32,
    id: u32,
}

impl Pool {
    /// A bounded probe from a rotating start. Never waits.
    fn claim(&'static self, begin: u64, id: u32) -> Option<Lease> {
        let start = self.next.fetch_add(1, Relaxed) as usize;
        for step in 0..PROBES.min(self.blocks.len()) {
            let index = (start + step) % self.blocks.len();
            let block = &self.blocks[index];
            if block.state.load(Relaxed) == 0 && block.state.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
                block.begin.store(begin, Relaxed);
                block.lease.store(id, Release);
                return Some(Lease { pool: self, index: index as u32, id });
            }
        }
        None
    }
}

impl Lease {
    fn block(&self) -> &'static Block {
        &self.pool.blocks[self.index as usize]
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let block = self.block();
        // Only the marks and tallies this lease used were ever written.
        let used = (block.count.load(Relaxed) as usize).min(MARK_CAP);
        for cell in &block.tally[..=used] {
            cell.store(0, Relaxed);
        }
        block.count.store(0, Relaxed);
        block.dropped.store(0, Relaxed);
        block.lease.store(0, Release);
        block.state.store(0, Release);
    }
}

/// Claim a block for a span that starts at `begin`.
pub(super) fn claim(begin: u64) -> Option<Lease> {
    let id = (super::super::serial() as u32).max(1);
    POOL.get()?.claim(begin, id)
}

// ---------------------------------------------------------------------------
// The thread's open span. Only the thread that entered the consumer writes
// its marks, so the mark hook takes no lock and no claim.

struct RowState {
    producer: Cell<u64>,
    rsp: Cell<u64>,
    up: Cell<u64>,
    mapping: Cell<u64>,
    gate: Cell<u32>,
    block: Cell<u32>,
    lease: Cell<u32>,
    consumer: Cell<u8>,
}

thread_local! {
    static ROWS: RowState = const {
        RowState {
            producer: Cell::new(0),
            rsp: Cell::new(0),
            up: Cell::new(0),
            mapping: Cell::new(0),
            gate: Cell::new(0),
            block: Cell::new(NO_BLOCK),
            lease: Cell::new(0),
            consumer: Cell::new(0),
        }
    };
}

pub(super) struct Track {
    pub(super) producer: u64,
    pub(super) rsp: u64,
    /// The address of the cursor's write position word.
    pub(super) up: u64,
    pub(super) mapping: u64,
    pub(super) gate: u32,
    pub(super) consumer: u8,
}

impl Lease {
    /// The block index and lease id the thread's state keeps.
    pub(super) fn handle(&self) -> (u32, u32) {
        (self.index, self.id)
    }

    #[cfg(test)]
    fn begin_address(&self) -> u64 {
        self.block().begin.load(Relaxed)
    }
}

/// Start collecting for the span just opened on this thread. With no lease the
/// thread's state is cleared, so an older span's marks cannot continue.
pub(super) fn track(handle: Option<(u32, u32)>, with: &Track) {
    let _ = ROWS.try_with(|state| {
        state.block.set(NO_BLOCK);
        let Some((index, id)) = handle else { return };
        state.producer.set(with.producer);
        state.rsp.set(with.rsp);
        state.up.set(with.up);
        state.mapping.set(with.mapping);
        state.gate.set(with.gate);
        state.lease.set(id);
        state.consumer.set(with.consumer);
        state.block.set(index);
    });
}

/// The span closed or was replaced.
pub(super) fn untrack(producer: u64, rsp: u64) {
    let _ = ROWS.try_with(|state| {
        if state.producer.get() == producer && state.rsp.get() == rsp {
            state.block.set(NO_BLOCK);
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Marked {
    Ignored,
    Stored,
    Dropped,
}

/// One marker hit. `read_up` reads the cursor's write position. A hit that
/// belongs to this thread's open span but cannot be stored flags the block, so
/// its span is never resolved from an incomplete list.
fn mark(
    state: &RowState, pool: &Pool, gate: u32, site: usize, rsp: u64,
    producer: impl FnOnce() -> Option<u64>, read_up: impl FnOnce(u64, u64) -> Option<u64>,
) -> Marked {
    let index = state.block.get();
    let Some(row) = ROW_SITES.get(site) else { return Marked::Ignored };
    if index == NO_BLOCK
        || state.gate.get() != gate
        || u32::from(state.consumer.get()) != row.consumer
        || state.rsp.get() != rsp
    {
        return Marked::Ignored;
    }
    if producer() != Some(state.producer.get()) {
        return Marked::Ignored;
    }
    let Some(block) = pool.blocks.get(index as usize) else { return Marked::Ignored };
    if block.lease.load(Acquire) != state.lease.get() {
        return Marked::Ignored;
    }
    let count = block.count.load(Relaxed) as usize;
    let offset = read_up(state.up.get(), state.mapping.get()).and_then(|up| up.checked_sub(block.begin.load(Relaxed)));
    match offset {
        Some(offset) if offset < OFFSET_LIMIT && count < MARK_CAP => {
            block.marks[count].store(((offset as u32) << 2) | site as u32, Relaxed);
            block.count.store(count as u32 + 1, Release);
            Marked::Stored
        }
        _ => {
            block.dropped.fetch_add(1, Relaxed);
            Marked::Dropped
        }
    }
}

/// At the sites in `ROW_SITES`. The hook's argument is the site index. The
/// frame test is the exit hook's: the consumer's frame pointer plus 8 is the
/// stack pointer its entry saw.
pub(crate) extern "sysv64" fn row_hook(regs: *const u64, site: u32) {
    let gate = ROWS_GATE.load(Relaxed);
    if gate == 0 {
        return;
    }
    let Some(pool) = POOL.get() else { return };
    let Some(rsp) = super::super::saved(regs, 5).checked_add(8) else { return };
    let _ = ROWS.try_with(|state| {
        mark(state, pool, gate, site as usize, rsp, super::super::producer, |address, mapping| {
            let mut word = [0; 8];
            copy_checked_walk(address, &mut word, mapping).ok()?;
            Some(u64::from_le_bytes(word))
        })
    });
}

// ---------------------------------------------------------------------------
// Attribution of decoded draws.

fn tally_add(cell: &AtomicU64, tag: u64, add: u64) {
    let tag = tag & 0xffff_ffff;
    let _ = cell.fetch_update(Relaxed, Relaxed, |word| {
        let (held, best, count) = (word >> 32, (word >> 16) & 0xffff, word & 0xffff);
        Some(if held == tag {
            (tag << 32) | (best << 16) | (count + add).min(0xffff)
        } else {
            (tag << 32) | (best.max(count) << 16) | add.min(0xffff)
        })
    });
}

fn tally_get(word: u64) -> u64 {
    ((word >> 16) & 0xffff).max(word & 0xffff)
}

/// How many marks lie at or before `offset`.
fn marks_through(block: &Block, count: usize, offset: u64) -> usize {
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = (low + high) / 2;
        if u64::from(block.marks[middle].load(Relaxed) >> 2) <= offset {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

/// A decoded draw at `at` fell in this span. It belongs to the last mark at or
/// before it, or to the "before" cell when it precedes every mark.
pub(super) fn note_draw(span: &Span, number: u64, at: u64) {
    let Some(lease) = &span.lease else { return };
    let block = lease.block();
    let count = (block.count.load(Acquire) as usize).min(MARK_CAP);
    let offset = at.saturating_sub(block.begin.load(Relaxed));
    tally_add(&block.tally[marks_through(block, count, offset)], number, 1);
}

fn add_row(join: &mut Join, draws: u64) {
    match draws {
        0 => join.rows_0 += 1,
        1 => join.rows_1 += 1,
        _ => {
            join.rows_2 += 1;
            join.draws_no_row += draws - 2;
        }
    }
}

/// Resolve a span's rows from its marks. `marks` gives each mark's site and
/// its draws in order, and `before` the draws ahead of the first mark. A row
/// without a mark never called the issue function, so it issued no draw.
/// None when the marks cannot be rows of this consumer.
pub(super) fn join_rows(
    consumer: u8, rows: u64, marks: impl Iterator<Item = (u8, u64)>, before: u64,
) -> Option<Join> {
    let mut join = Join { draws_no_row: before, ..Join::default() };
    let (mut marked, mut open) = (0u64, None::<u64>);
    for (site, draws) in marks {
        match (consumer, site) {
            (0, 0) => {
                add_row(&mut join, draws);
                marked += 1;
            }
            (1, 1) if open.is_none() => open = Some(draws),
            (1, 2) => {
                add_row(&mut join, open.take().unwrap_or(0) + draws);
                marked += 1;
            }
            _ => return None,
        }
    }
    if open.is_some() || marked > rows {
        return None;
    }
    join.rows_0 += rows - marked;
    join.marked = marked;
    join.by_marker = rows;
    Some(join)
}

/// The join of a span that kept marks, or None when it must stay unresolved:
/// no marks were collected, one was dropped, the marks do not fit the
/// consumer, or the per-row draws do not add up to the span's draws.
pub(super) fn marked_join(span: &Span, draws: u64) -> Option<Join> {
    let block = span.lease.as_ref()?.block();
    if block.dropped.load(Relaxed) != 0 {
        return None;
    }
    let count = (block.count.load(Acquire) as usize).min(MARK_CAP);
    let before = tally_get(block.tally[0].load(Relaxed));
    let each = |i: usize| tally_get(block.tally[i + 1].load(Relaxed));
    let join = join_rows(
        span.consumer,
        span.rows,
        (0..count).map(|i| ((block.marks[i].load(Relaxed) & SITE_MASK) as u8, each(i))),
        before,
    )?;
    ((0..count).map(each).sum::<u64>() + before == draws).then_some(join)
}

/// Marks dropped on this span, for the window's `marks_dropped`.
pub(super) fn dropped(span: &Span) -> u64 {
    span.lease.as_ref().map_or(0, |lease| u64::from(lease.block().dropped.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The bytes at the three sites in the shipped image: the displaced
    // register moves, then the rest of the setup and the call.
    const CODE: [(usize, &[u8]); 3] = [
        (0, &[0x4c, 0x89, 0xef, 0x48, 0x89, 0xde, 0xe8, 0x82, 0x50, 0x00, 0x00]),
        (1, &[0x4c, 0x89, 0xe7, 0x48, 0x89, 0xde, 0x31, 0xd2, 0xe8, 0x3f, 0x4b, 0x00, 0x00]),
        (2, &[0x4c, 0x89, 0xe7, 0x48, 0x89, 0xde, 0x31, 0xd2, 0xe8, 0x1c, 0x4b, 0x00, 0x00]),
    ];

    fn code_at(rva: u64, len: usize) -> Option<Vec<u8>> {
        let (index, code) = CODE.iter().find(|(i, _)| ROW_SITES[*i].rva == rva)?;
        (code.len() == len && ROW_SITES[*index].fp_len == len).then(|| code.to_vec())
    }

    fn leaked_pool(blocks: usize) -> &'static Pool {
        Box::leak(Box::new(Pool::new(blocks)))
    }

    fn state_for(pool: &'static Pool, begin: u64, consumer: u8) -> (RowState, Lease) {
        let lease = pool.claim(begin, 7).unwrap();
        let state = RowState {
            producer: Cell::new(9),
            rsp: Cell::new(0x7000),
            up: Cell::new(0x5000),
            mapping: Cell::new(1),
            gate: Cell::new(4),
            block: Cell::new(lease.index),
            lease: Cell::new(lease.id),
            consumer: Cell::new(consumer),
        };
        (state, lease)
    }

    #[test]
    fn the_three_sites_fingerprint_and_decode_as_whole_instructions_before_the_call() {
        for (index, code) in CODE {
            let site = &ROW_SITES[index];
            assert_eq!(code.len(), site.fp_len);
            assert_eq!(crate::titlefix::fnv1a(code), site.hash);
            assert!(shape_ok(site, code), "site {index}");
        }
        assert_eq!(judge([true, true], code_at), ([true, true], 0));
    }

    #[test]
    fn a_site_that_is_not_on_an_instruction_boundary_or_calls_elsewhere_is_refused() {
        let site = &ROW_SITES[0];
        let mut moved = CODE[0].1.to_vec();
        moved[7] ^= 1;
        assert!(!shape_ok(site, &moved));
        // The hook length cuts the first instruction in two.
        let split = RowSite { rva: site.rva, len: 4, fp_len: site.fp_len, hash: site.hash, consumer: 0 };
        assert!(!shape_ok(&split, CODE[0].1));
        // A displaced branch is refused.
        let branch = [0x74, 0x02, 0x48, 0x89, 0xde, 0xe8, 0x82, 0x50, 0x00, 0x00];
        let branchy = RowSite { rva: site.rva, len: 5, fp_len: branch.len(), hash: 0, consumer: 0 };
        assert!(!shape_ok(&branchy, &branch));
        assert!(!shape_ok(site, &CODE[0].1[..10]));
    }

    #[test]
    fn a_failed_fingerprint_removes_only_its_consumer() {
        let bad = |rva: u64, len: usize| code_at(rva, len).map(|mut code| {
            if rva == ROW_SITES[2].rva { code[0] ^= 1; }
            code
        });
        assert_eq!(judge([true, true], bad), ([true, false], 1));
        assert_eq!(judge([false, true], code_at), ([false, true], 0));
        assert_eq!(judge([true, true], |_, _| None), ([false, false], 3));
    }

    #[test]
    fn blocks_are_claimed_without_waiting_and_freed_on_drop() {
        let pool = leaked_pool(2);
        let a = pool.claim(0x100, 1).unwrap();
        let b = pool.claim(0x200, 2).unwrap();
        assert_ne!(a.index, b.index);
        assert!(pool.claim(0x300, 3).is_none());
        let freed = a.index;
        a.block().count.store(2, Relaxed);
        a.block().tally[2].store(5, Relaxed);
        drop(a);
        let c = pool.claim(0x400, 4).unwrap();
        assert_eq!(c.index, freed);
        assert_eq!(c.block().count.load(Relaxed), 0);
        assert_eq!(c.block().tally[2].load(Relaxed), 0);
        assert_eq!(c.begin_address(), 0x400);
        drop(b);
    }

    #[test]
    fn a_mark_stores_its_offset_and_site_in_order() {
        let pool = leaked_pool(1);
        let (state, lease) = state_for(pool, 0x5000, 1);
        let read = |at: u64| move |address: u64, _: u64| (address == 0x5000).then_some(at);
        assert_eq!(mark(&state, pool, 4, 1, 0x7000, || Some(9), read(0x5010)), Marked::Stored);
        assert_eq!(mark(&state, pool, 4, 2, 0x7000, || Some(9), read(0x5010)), Marked::Stored);
        assert_eq!(mark(&state, pool, 4, 2, 0x7000, || Some(9), read(0x5040)), Marked::Stored);
        let block = lease.block();
        assert_eq!(block.count.load(Relaxed), 3);
        assert_eq!(block.marks[0].load(Relaxed), (0x10 << 2) | 1);
        assert_eq!(block.marks[2].load(Relaxed), (0x40 << 2) | 2);
        assert_eq!(block.dropped.load(Relaxed), 0);
    }

    #[test]
    fn a_hit_of_another_frame_thread_window_or_consumer_is_ignored_and_never_flags() {
        let pool = leaked_pool(1);
        let (state, lease) = state_for(pool, 0x5000, 0);
        let read = |_: u64, _: u64| Some(0x5010);
        // Site 1 belongs to consumer 1, this span is consumer 0.
        assert_eq!(mark(&state, pool, 4, 1, 0x7000, || Some(9), read), Marked::Ignored);
        assert_eq!(mark(&state, pool, 4, 0, 0x6ff8, || Some(9), read), Marked::Ignored);
        assert_eq!(mark(&state, pool, 4, 0, 0x7000, || Some(8), read), Marked::Ignored);
        assert_eq!(mark(&state, pool, 4, 0, 0x7000, || None, read), Marked::Ignored);
        assert_eq!(mark(&state, pool, 5, 0, 0x7000, || Some(9), read), Marked::Ignored);
        assert_eq!(mark(&state, pool, 4, 7, 0x7000, || Some(9), read), Marked::Ignored);
        // A stale thread state whose block was freed and leased again.
        lease.block().lease.store(99, Relaxed);
        assert_eq!(mark(&state, pool, 4, 0, 0x7000, || Some(9), read), Marked::Ignored);
        assert_eq!(lease.block().count.load(Relaxed), 0);
        assert_eq!(lease.block().dropped.load(Relaxed), 0);
        state.block.set(NO_BLOCK);
        lease.block().lease.store(7, Relaxed);
        assert_eq!(mark(&state, pool, 4, 0, 0x7000, || Some(9), read), Marked::Ignored);
    }

    #[test]
    fn an_unreadable_cursor_a_full_block_or_a_far_offset_drops_and_flags() {
        let pool = leaked_pool(1);
        let (state, lease) = state_for(pool, 0x5000, 0);
        let block = lease.block();
        assert_eq!(mark(&state, pool, 4, 0, 0x7000, || Some(9), |_, _| None), Marked::Dropped);
        assert_eq!(mark(&state, pool, 4, 0, 0x7000, || Some(9), |_, _| Some(0x4ff8)), Marked::Dropped);
        assert_eq!(
            mark(&state, pool, 4, 0, 0x7000, || Some(9), |_, _| Some(0x5000 + OFFSET_LIMIT)),
            Marked::Dropped
        );
        assert_eq!(block.dropped.load(Relaxed), 3);
        block.dropped.store(0, Relaxed);
        for _ in 0..MARK_CAP {
            assert_eq!(mark(&state, pool, 4, 0, 0x7000, || Some(9), |_, _| Some(0x5004)), Marked::Stored);
        }
        assert_eq!(mark(&state, pool, 4, 0, 0x7000, || Some(9), |_, _| Some(0x5004)), Marked::Dropped);
        assert_eq!(block.count.load(Relaxed) as usize, MARK_CAP);
        assert_eq!(block.dropped.load(Relaxed), 1);
    }

    #[test]
    fn rows_are_resolved_for_consumer_zero_with_unmarked_rows_as_no_draw() {
        // Four rows: marks drew 1, 0 and 2. The fourth row never called.
        let marks = [(0, 1), (0, 0), (0, 2)].into_iter();
        let join = join_rows(0, 4, marks, 0).unwrap();
        assert_eq!((join.rows_0, join.rows_1, join.rows_2), (2, 1, 1));
        assert_eq!((join.marked, join.by_marker, join.unresolved, join.draws_no_row), (3, 4, 0, 0));
        // Draws past two a row, and draws before the first mark, belong to no row.
        let join = join_rows(0, 1, [(0, 5)].into_iter(), 2).unwrap();
        assert_eq!((join.rows_2, join.draws_no_row), (1, 5));
        assert_eq!(join_rows(0, 0, std::iter::empty(), 0), Some(Join::default()));
    }

    #[test]
    fn a_consumer_one_row_ends_at_its_second_call() {
        // Row one: both calls, one draw each. Row two: the second call only.
        // Row three: both calls, no draw. Row four never called.
        let sites = [(1u8, 1u64), (2, 1), (2, 1), (1, 0), (2, 0)];
        let join = join_rows(1, 4, sites.into_iter(), 0).unwrap();
        assert_eq!((join.rows_0, join.rows_1, join.rows_2), (2, 1, 1));
        assert_eq!((join.marked, join.by_marker), (3, 4));
    }

    #[test]
    fn marks_that_do_not_fit_the_consumer_stay_unresolved() {
        assert_eq!(join_rows(0, 3, [(1, 0)].into_iter(), 0), None);
        assert_eq!(join_rows(1, 3, [(0, 0)].into_iter(), 0), None);
        // A first call with no second call, and two first calls in a row.
        assert_eq!(join_rows(1, 3, [(1, 1)].into_iter(), 0), None);
        assert_eq!(join_rows(1, 3, [(1, 1), (1, 0), (2, 0)].into_iter(), 0), None);
        // More marked rows than rows.
        assert_eq!(join_rows(0, 1, [(0, 0), (0, 0)].into_iter(), 0), None);
    }

    #[test]
    fn a_draw_goes_to_the_last_mark_at_or_before_it_and_a_replay_is_not_counted_twice() {
        let pool = leaked_pool(1);
        let (state, lease) = state_for(pool, 0x5000, 0);
        for at in [0x5010u64, 0x5010, 0x5040] {
            mark(&state, pool, 4, 0, 0x7000, || Some(9), |_, _| Some(at));
        }
        let span = Span::new(4, 0, 1, 0x100, 0x200, 0x240, 4).with_lease(lease);
        // Invocation 7 draws one at 0x5004 (before every mark), one at 0x5018
        // (second mark, the first has the same offset), one at 0x5044.
        for at in [0x5004u64, 0x5018, 0x5044] {
            note_draw(&span, 7, at);
            span.draw(7);
        }
        // A replay of the same buffer repeats each draw.
        for at in [0x5004u64, 0x5018, 0x5044] {
            note_draw(&span, 8, at);
            span.draw(8);
        }
        assert_eq!(span.draws(), 3);
        let join = marked_join(&span, span.draws()).unwrap();
        // The draw before the first mark has no row. Marks: 0, 1 and 1 draws,
        // and the fourth row never called.
        assert_eq!((join.rows_0, join.rows_1, join.rows_2), (2, 2, 0));
        assert_eq!((join.draws_no_row, join.marked, join.by_marker), (1, 3, 4));
        // The per-row sum must equal the span's draws.
        assert_eq!(marked_join(&span, 4), None);
        // A dropped mark leaves the span unresolved.
        span.lease.as_ref().unwrap().block().dropped.store(1, Relaxed);
        assert_eq!(marked_join(&span, 3), None);
        assert_eq!(dropped(&span), 1);
    }

    #[test]
    fn the_control_needs_ready_hooks_and_follows_its_window() {
        // No marker hooks are installed in a test, so arming stays off.
        arm(5, true);
        assert_eq!(gate_now(), 0);
        assert_eq!(gate_for(5, 0), 0);
        ROWS_GATE.store(5, Relaxed);
        end(4);
        assert_eq!(gate_now(), 5);
        end(5);
        assert_eq!(gate_now(), 0);
        ROWS_GATE.store(6, Relaxed);
        stop();
        assert_eq!(gate_now(), 0);
    }
}
