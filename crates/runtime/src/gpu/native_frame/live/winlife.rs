//! The lifecycle rules of the live windows (`winhost`), as pure functions and plain data: no device call and no lock is taken here, so a
//! unit test runs each rule on made-up device reports (`winlife_tests.rs`). The windows themselves, their list and the host seam are in
//! `winhost`; this file decides what is dropped, when a refusal is asked again, how a narrow retry is cut and which window holds a range.
//!
//! The rules (the sources are quoted where each is used):
//!
//! * Budget: what the device offers. `VkPhysicalDeviceMemoryBudgetPropertiesEXT` `heapUsage` and `heapBudget` of every heap an import
//!   can be made in (`VkMemoryHostPointerPropertiesEXT.memoryTypeBits`), and `VkPhysicalDeviceLimits.maxMemoryAllocationCount` for the
//!   number of windows. A device that offers no budget is a named fallback (`Pressure::unreported`): the count rules run, and nothing
//!   is dropped for bytes by a guess.
//! * Eviction: one pass per flip, longest unused first (`pick_cold`), at most `EVICT_BYTES_PER_FLIP` bytes per pass, never a window a
//!   not yet complete epoch used (the caller passes only windows whose stamp is at most the newest complete epoch).
//! * Refusal: a driver's refusal is held for `HOLD_EPOCHS` flips (`Refused::held`), then asked again; `import_not_coherent` is a fact of
//!   the memory types the device offers for the pointer and stays.
//! * Lookup: `TileIndex`, windows listed by every `WINDOW` tile they touch: the holder of a range is found in the tile of its base.

use super::super::name;
use super::{HeapReport, HEAPS, WINDOW};
use std::collections::HashMap;

/// The room the engine keeps below a heap's budget: eviction starts when a heap's usage passes `budget - EVICT_ROOM`. An engine policy
/// constant (the old core kept 1 GiB, `exec.rs` `HOST_ROOM`; a hint, never read at run time).
pub(super) const EVICT_ROOM: u64 = 1 << 30;
/// Where an eviction pass aims: usage at most `budget - EVICT_TARGET` (the old core's 1.5 GiB below the budget; a hint).
pub(super) const EVICT_TARGET: u64 = 1536 << 20;
/// The most bytes one pass drops (the old core froze the game for 9.4 s dropping 13.9 GB in one pass; a hint). One window larger than
/// this is dropped alone (a window is never cut), so a pass is bounded by this or by one window.
pub(super) const EVICT_BYTES_PER_FLIP: u64 = 512 << 20;
/// How many flips a driver's refusal of a window is held before the window is asked for again (the old core held for 250 ms, 15 flips
/// at 60 flips a second; a hint).
pub(super) const HOLD_EPOCHS: u64 = 15;

/// What presses on the windows now: bytes to give back, the heaps pressed, and windows to give back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Pressure {
    /// Bytes to drop so that the most pressed heap is at `budget - EVICT_TARGET`.
    pub bytes: u64,
    /// The heaps (bit per heap index) whose usage passed `budget - EVICT_ROOM`.
    pub heaps: u32,
    /// Windows to drop so that the count is `cap * 3 / 4`.
    pub count: usize,
    /// The device offered no budget for the heaps imports are made in: no byte pressure (counted, `window_budget_unreported`).
    pub unreported: bool,
}

impl Pressure {
    /// The pressure of `report` (`VkPhysicalDeviceMemoryBudgetPropertiesEXT`, None without `VK_EXT_memory_budget`) over the heaps in
    /// `mask`, and of `live` windows (those that count against the allocation limit) against a cap of `cap` windows.
    pub(super) fn of(report: Option<&HeapReport>, mask: u32, live: usize, cap: usize) -> Pressure {
        let mut p = Pressure::default();
        let mut seen = false;
        if let Some(r) = report {
            for h in 0..HEAPS {
                if mask >> h & 1 == 0 {
                    continue;
                }
                let (usage, budget) = r[h];
                // (A heap with no budget in the report is one the device did not report.)
                if budget == 0 {
                    continue;
                }
                seen = true;
                if usage > budget.saturating_sub(EVICT_ROOM) {
                    p.heaps |= 1 << h;
                    p.bytes = p.bytes.max(usage - budget.saturating_sub(EVICT_TARGET));
                }
            }
        }
        p.unreported = !seen;
        if live >= cap - cap / 8 {
            p.count = live.saturating_sub(cap * 3 / 4);
        }
        p
    }

    pub(super) fn none(&self) -> bool {
        self.bytes == 0 && self.count == 0
    }
}

/// A window that may be dropped: no epoch that is not complete used it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cand {
    pub start: u64,
    pub size: u64,
    /// The epoch the window was last looked up in.
    pub last: u64,
    /// The heaps an import of it was made in (0: a copy, which is in system memory the budget also counts).
    pub heaps: u32,
}

/// The windows to drop, longest unused first (ties by start), until the pressure is met or `byte_cap` bytes are picked. A window serves
/// the byte pressure when it is in a pressed heap (or is a copy); every window serves the count pressure. The order is strict: the pass
/// ends at the first window that would pass the byte cap, so a hotter window is never dropped before a colder one.
pub(super) fn pick_cold(mut cands: Vec<Cand>, p: &Pressure, byte_cap: u64) -> Vec<u64> {
    cands.sort_unstable_by_key(|c| (c.last, c.start));
    let (mut bytes, mut count, mut picked_bytes) = (p.bytes, p.count, 0u64);
    let mut out = Vec::new();
    for c in cands {
        if bytes == 0 && count == 0 {
            break;
        }
        if picked_bytes > 0 && picked_bytes.saturating_add(c.size) > byte_cap {
            break;
        }
        let bytes_serve = bytes > 0 && (c.heaps == 0 || c.heaps & p.heaps != 0);
        if !bytes_serve && count == 0 {
            continue;
        }
        if bytes_serve {
            bytes = bytes.saturating_sub(c.size);
        }
        count = count.saturating_sub(1);
        picked_bytes += c.size;
        out.push(c.start);
    }
    out
}

/// A window the driver refused: the name, the epoch it was refused in, and how many reaps had freed something then (a free changes the
/// room, so a refusal is asked again after one).
#[derive(Clone, Copy, Debug)]
pub(super) struct Refused {
    pub name: &'static str,
    pub epoch: u64,
    pub freed: u64,
}

impl Refused {
    /// Whether the refusal still answers: `import_not_coherent` always (a fact of the device's memory types for the pointer); the
    /// driver's refusal for `HOLD_EPOCHS` epochs, and only while nothing was freed since.
    pub(super) fn held(&self, now: u64, freed: u64) -> bool {
        self.name == name::IMPORT_NOT_COHERENT || (now < self.epoch.saturating_add(HOLD_EPOCHS) && freed == self.freed)
    }
}

/// The narrow cut of a request [base, end) after its tile's import was refused: start and size cut to multiples of the alignment `a`
/// (`VkImportMemoryHostPointerInfoEXT::pHostPointer` and `VkMemoryAllocateInfo::allocationSize` must be multiples of
/// `minImportedHostPointerAlignment`): [base rounded down, end rounded up).
pub(super) fn narrow_cut(base: u64, end: u64, a: u64) -> (u64, u64) {
    (base - base % a, end.next_multiple_of(a))
}

/// The windows by the `WINDOW` tiles they touch: a window of [start, end) is listed in every tile from `start / WINDOW` to
/// `(end - 1) / WINDOW`, as (start, end). The holder of a range is in the list of the tile of the range's base (a window that holds the
/// base touches that tile), so a lookup reads one list, however many windows there are.
#[derive(Default)]
pub(super) struct TileIndex {
    tiles: HashMap<u64, Vec<(u64, u64)>>,
}

impl TileIndex {
    pub(super) fn insert(&mut self, start: u64, end: u64) {
        for t in start / WINDOW..=(end - 1) / WINDOW {
            self.tiles.entry(t).or_default().push((start, end));
        }
    }

    pub(super) fn remove(&mut self, start: u64, end: u64) {
        for t in start / WINDOW..=(end - 1) / WINDOW {
            if let Some(v) = self.tiles.get_mut(&t) {
                v.retain(|&(s, _)| s != start);
                if v.is_empty() {
                    self.tiles.remove(&t);
                }
            }
        }
    }

    /// The start of the window that holds [base, end): the largest start of those that start at or before `base` and end at or after
    /// `end`.
    pub(super) fn holder(&self, base: u64, end: u64) -> Option<u64> {
        self.tiles.get(&(base / WINDOW))?.iter().filter(|&&(s, e)| s <= base && e >= end).map(|&(s, _)| s).max()
    }

    /// How many tiles are listed (a test reads it).
    #[cfg(test)]
    pub(super) fn tiles(&self) -> usize {
        self.tiles.len()
    }

    /// The starts listed in tile `t` (a test reads it).
    #[cfg(test)]
    pub(super) fn starts_in(&self, t: u64) -> Vec<u64> {
        let mut v: Vec<u64> = self.tiles.get(&t).map(|v| v.iter().map(|x| x.0).collect()).unwrap_or_default();
        v.sort_unstable();
        v
    }
}
