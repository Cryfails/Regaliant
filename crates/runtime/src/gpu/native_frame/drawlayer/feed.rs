//! The join of a title draw record to the draw packet its AGC import wrote (owner G488, G171, unit FW).
//!
//! Exact, and nothing is guessed. The title's draw hook (`handlers`) runs on the title thread right before the title calls the AGC
//! draw import, and states the record of that draw: `pend` keeps it for this thread. The import writes its packet and calls `bind`
//! with the packet's address, the command buffer, the guard index it was entered through and its own count or offset: the pending
//! record joins that packet only if the command buffer, the guard and the arguments are the record's. The reader decodes the
//! packet at the same address and calls `take` with the packet's opcode and payload: the oldest record bound there comes back
//! only if its kind and arguments are the packet's. Every record or packet that does not join is counted by name (`NAMES`), and
//! the first few mismatches print what differed, so a wrong key shows at once (if the encoder's command buffer word `[E+0]` is not
//! the import's `cb`, `bind_mismatch` equals the draw count on the first flip).
//!
//! Off, this costs one relaxed load in each draw import (`installed()`) and one in the reader's draw: nothing is kept.
//!
//! The import side is the one call `feed::bind(packet, cb, guard, count, offset)` in `hle/libs/agc_cmd.rs` (a file of another
//! unit: the exact edit is in the unit report). The reader side is `take` from `draw.rs`, which has the packet's address
//! (`CommandCtx::at`), opcode and payload itself.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use parking_lot::Mutex;

use super::state::{DrawKind, DrawRecord};
use crate::hle::libs::agc_cmd::op;

/// The counters, in order. One relaxed add each.
pub(crate) const NAMES: [&str; 9] = [
    "bound", "import_without_record", "bind_mismatch", "rebound", "stale", "taken", "packet_without_record", "take_mismatch",
    "overflow",
];
const BOUND_OK: usize = 0;
const IMPORT_WITHOUT_RECORD: usize = 1;
const BIND_MISMATCH: usize = 2;
const REBOUND: usize = 3;
const STALE: usize = 4;
const TAKEN: usize = 5;
const PACKET_WITHOUT_RECORD: usize = 6;
const TAKE_MISMATCH: usize = 7;
const OVERFLOW: usize = 8;

/// Records kept at one packet address (packet memory is reused frame after frame: the reader takes them oldest first).
pub(crate) const PER_PACKET: usize = 4;
/// Packet addresses kept. A full table is cleared, and the records it held are counted `overflow`.
pub(crate) const PACKET_CAP: usize = 1 << 16;
/// Mismatches that print what differed.
const MISMATCH_LINES: u32 = 8;

/// The guard index of a draw kind: the order of `native_pass::draw_sites::GUARDS` (0 `DrawIndexAuto`, 2 `DrawIndexOffset`,
/// 3 `DrawIndirect`, 5 `DrawIndexIndirectMulti`, 6 `DrawIndexIndirect`; 1, 4 and 7 are guards the title never uses).
pub(crate) fn guard_of(kind: DrawKind) -> usize {
    match kind {
        DrawKind::Auto | DrawKind::Rect | DrawKind::ToolkitAuto => 0,
        DrawKind::IndexOffset | DrawKind::IndexOffsetInstanced => 2,
        DrawKind::Indirect => 3,
        DrawKind::IndexIndirectMulti => 5,
        DrawKind::IndexIndirect => 6,
    }
}

/// The opcode of the packet the import of this kind writes.
pub(crate) fn opcode_of(kind: DrawKind) -> u32 {
    match kind {
        DrawKind::Auto | DrawKind::Rect | DrawKind::ToolkitAuto => op::DRAW_INDEX_AUTO,
        DrawKind::IndexOffset | DrawKind::IndexOffsetInstanced => op::DRAW_INDEX_OFFSET_2,
        DrawKind::Indirect => op::DRAW_INDIRECT,
        DrawKind::IndexIndirect => op::DRAW_INDEX_INDIRECT,
        DrawKind::IndexIndirectMulti => op::DRAW_INDEX_INDIRECT_MULTI,
    }
}

/// Whether the arguments the import was called with are the record's: the vertex or index count (and the first index for the
/// indexed form) for the direct draws, the argument buffer offset for the indirect ones.
pub(crate) fn arguments_are(record: &DrawRecord, count: u32, offset: u32) -> bool {
    match record.kind {
        DrawKind::Auto | DrawKind::Rect | DrawKind::ToolkitAuto => record.count == count,
        DrawKind::IndexOffset | DrawKind::IndexOffsetInstanced => record.count == count && record.first_index == offset,
        DrawKind::Indirect | DrawKind::IndexIndirect | DrawKind::IndexIndirectMulti => record.extra.offset == offset,
    }
}

/// Whether a decoded packet is the record's: the opcode of its kind and the payload dwords that carry the same arguments.
/// `DRAW_INDEX_AUTO` carries the count first, `DRAW_INDEX_OFFSET_2` `[max size, offset, count, initiator]`, the indirect forms
/// the offset first.
pub(crate) fn packet_is(record: &DrawRecord, opcode: u32, payload: &[u32]) -> bool {
    if opcode != opcode_of(record.kind) {
        return false;
    }
    match record.kind {
        DrawKind::Auto | DrawKind::Rect | DrawKind::ToolkitAuto => payload.first() == Some(&record.count),
        DrawKind::IndexOffset | DrawKind::IndexOffsetInstanced => {
            payload.get(2) == Some(&record.count) && payload.get(1) == Some(&record.first_index)
        }
        DrawKind::Indirect | DrawKind::IndexIndirect | DrawKind::IndexIndirectMulti => {
            payload.first() == Some(&record.extra.offset)
        }
    }
}

/// The table of bound records and its counters. The shipping build has one (`GLOBAL`); a test builds its own.
pub(crate) struct Feed {
    counts: [AtomicU64; NAMES.len()],
    bound: Mutex<Option<HashMap<u64, VecDeque<Arc<DrawRecord>>>>>,
    mismatch_lines: AtomicU32,
    /// What `delta` last returned.
    printed: Mutex<[u64; NAMES.len()]>,
}

impl Feed {
    pub(crate) const fn new() -> Feed {
        Feed {
            counts: [const { AtomicU64::new(0) }; NAMES.len()],
            bound: Mutex::new(None),
            mismatch_lines: AtomicU32::new(0),
            printed: Mutex::new([0; NAMES.len()]),
        }
    }

    fn count(&self, index: usize) {
        self.counts[index].fetch_add(1, Relaxed);
    }

    pub(crate) fn counts(&self) -> [u64; NAMES.len()] {
        std::array::from_fn(|index| self.counts[index].load(Relaxed))
    }

    /// What the counters gained since the last call (the per-flip line).
    pub(crate) fn delta(&self) -> [u64; NAMES.len()] {
        let now = self.counts();
        let mut printed = self.printed.lock();
        let gained = std::array::from_fn(|index| now[index].saturating_sub(printed[index]));
        *printed = now;
        gained
    }

    /// The import wrote the packet at `packet` for command buffer `cb`, through guard `guard`, with its own `count` and `offset`
    /// (0 for the form that has none). `pending` is the record this thread's last draw hook stated.
    pub(crate) fn bind(&self, pending: Option<Arc<DrawRecord>>, packet: u64, cb: u64, guard: usize, count: u32, offset: u32) {
        let Some(record) = pending else { return self.count(IMPORT_WITHOUT_RECORD) };
        if packet == 0 || record.command_buffer != cb || guard_of(record.kind) != guard || !arguments_are(&record, count, offset) {
            self.count(BIND_MISMATCH);
            if self.mismatch_lines.fetch_add(1, Relaxed) < MISMATCH_LINES {
                crate::info!(
                    "NFRAME LIVE drawlayer feed bind_mismatch kind={:?} packet={packet:#x} record_cb={:#x} import_cb={cb:#x} \
                     record_guard={} import_guard={guard} record_count={} import_count={count} record_first={} import_offset={offset} \
                     record_offset={}",
                    record.kind, record.command_buffer, guard_of(record.kind), record.count, record.first_index, record.extra.offset
                );
            }
            return;
        }
        let mut table = self.bound.lock();
        let map = table.get_or_insert_with(HashMap::new);
        if map.len() >= PACKET_CAP && !map.contains_key(&packet) {
            let lost: usize = map.values().map(VecDeque::len).sum();
            self.counts[OVERFLOW].fetch_add(lost as u64, Relaxed);
            map.clear();
        }
        let queue = map.entry(packet).or_default();
        if !queue.is_empty() {
            self.count(REBOUND);
        }
        if queue.len() == PER_PACKET {
            queue.pop_front();
            self.count(STALE);
        }
        queue.push_back(record);
        self.count(BOUND_OK);
    }

    /// The reader decoded a draw packet at `packet` (`opcode`, `payload`): the oldest record bound there, when its kind and
    /// arguments are the packet's. A record that is not taken stays out of the table either way (it was the packet's, and the
    /// packet is decoded once).
    pub(crate) fn take(&self, packet: u64, opcode: u32, payload: &[u32]) -> Option<Arc<DrawRecord>> {
        let record = {
            let mut table = self.bound.lock();
            match table.as_mut() {
                Some(map) => match map.get_mut(&packet) {
                    Some(queue) => {
                        let first = queue.pop_front();
                        if queue.is_empty() {
                            map.remove(&packet);
                        }
                        first
                    }
                    None => None,
                },
                None => None,
            }
        };
        match record {
            None => {
                self.count(PACKET_WITHOUT_RECORD);
                None
            }
            Some(record) if packet_is(&record, opcode, payload) => {
                self.count(TAKEN);
                Some(record)
            }
            Some(_) => {
                self.count(TAKE_MISMATCH);
                None
            }
        }
    }

    /// Records held now (diagnostic and tests).
    pub(crate) fn held(&self) -> usize {
        self.bound.lock().as_ref().map_or(0, |map| map.values().map(VecDeque::len).sum())
    }
}

static GLOBAL: Feed = Feed::new();

thread_local! {
    /// The record the last draw hook on this thread stated: the next draw import on this thread writes its packet.
    static PENDING: RefCell<Option<Arc<DrawRecord>>> = const { RefCell::new(None) };
    /// What VGT_INDEX_TYPE holds on the command buffers this thread builds: `(command buffer, flip, register value)`, at most
    /// `INDEX_TYPE_WAYS`, the oldest replaced. A command buffer is rebuilt every flip, so a value of an earlier flip is not its value now.
    static INDEX_TYPES: RefCell<Vec<(u64, u64, u32)>> = const { RefCell::new(Vec::new()) };
}

/// Command buffers a thread keeps an index type for.
const INDEX_TYPE_WAYS: usize = 8;

/// Called by the AGC index type imports (`agc_cmd::note_index_type`) after they write the register's packet: command buffer `cb` now holds
/// `value` in VGT_INDEX_TYPE (the register word: index size in bits 1:0, policy in bits 7:6, instance packing disable in bit 14). Every write of
/// the register the title makes goes through those imports (its seven sites call the same one), so the last note on `cb` in queue order is the
/// value a later draw on `cb` reads, whatever the encoder layer last asked for.
pub(crate) fn note_index_type(cb: u64, value: u32) {
    let flip = crate::gpu::FRAMES.load(Relaxed);
    let _ = INDEX_TYPES.try_with(|cell| {
        let Ok(mut types) = cell.try_borrow_mut() else { return };
        if let Some(entry) = types.iter_mut().find(|entry| entry.0 == cb) {
            *entry = (cb, flip, value);
        } else {
            if types.len() == INDEX_TYPE_WAYS {
                types.remove(0);
            }
            types.push((cb, flip, value));
        }
    });
}

/// What `cb`'s VGT_INDEX_TYPE holds now on this thread: the last value noted in this flip, or `None`.
pub(crate) fn index_type_of(cb: u64) -> Option<u32> {
    let flip = crate::gpu::FRAMES.load(Relaxed);
    INDEX_TYPES
        .try_with(|cell| {
            cell.try_borrow().ok().and_then(|types| types.iter().find(|entry| entry.0 == cb && entry.1 == flip).map(|entry| entry.2))
        })
        .ok()
        .flatten()
}

/// Called by `handlers` right after a draw record is pushed to the ring (on the title thread, before the title's import).
pub(crate) fn pend(record: &DrawRecord) {
    let record = Arc::new(*record);
    let _ = PENDING.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            *slot = Some(record);
        }
    });
}

/// Called by the AGC draw imports after they write a packet (`agc_cmd::feed_bound`). Takes this thread's pending record.
pub(crate) fn bind(packet: u64, cb: u64, guard: usize, count: u32, offset: u32) {
    let pending = PENDING.try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut slot| slot.take())).ok().flatten();
    // The import runs after every index type write the title made for this draw (the full-screen helper resets the type just before its
    // draw call), so the type the command buffer holds now is the draw's (owner G488, unit FW2).
    let pending = pending.map(|mut record| {
        let held = index_type_of(cb);
        if held != record.index_type {
            Arc::make_mut(&mut record).index_type = held;
        }
        record
    });
    GLOBAL.bind(pending, packet, cb, guard, count, offset);
}

/// Called by the draw lane for the draw it decodes at `packet`.
pub(crate) fn take(packet: u64, opcode: u32, payload: &[u32]) -> Option<Arc<DrawRecord>> {
    GLOBAL.take(packet, opcode, payload)
}

pub(crate) fn counts() -> [u64; NAMES.len()] {
    GLOBAL.counts()
}

/// The text of `values` as `name=n,...` for every nonzero value, or `-`.
pub(crate) fn named(values: &[u64]) -> String {
    let parts: Vec<String> =
        NAMES.iter().zip(values).filter(|pair| *pair.1 != 0).map(|(name, value)| format!("{name}={value}")).collect();
    if parts.is_empty() { "-".to_string() } else { parts.join(",") }
}

/// The line of one flip: what the join did since the last line, and what the answers did (`answer::take_delta`).
pub(crate) fn line_text(flip: u64, delta: &[u64; NAMES.len()], answered: &str, unanswered: &str) -> String {
    format!(
        "NFRAME LIVE drawlayer feed flip={flip} bound={} import_without_record={} bind_mismatch={} rebound={} stale={} taken={} \
         packet_without_record={} take_mismatch={} overflow={} answered={answered} unanswered={unanswered}",
        delta[BOUND_OK], delta[IMPORT_WITHOUT_RECORD], delta[BIND_MISMATCH], delta[REBOUND], delta[STALE], delta[TAKEN],
        delta[PACKET_WITHOUT_RECORD], delta[TAKE_MISMATCH], delta[OVERFLOW]
    )
}

/// The flip line's join counters since the last call.
pub(crate) fn delta() -> [u64; NAMES.len()] {
    GLOBAL.delta()
}
