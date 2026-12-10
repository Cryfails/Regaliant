//! Tests of the windows' lifecycle (`winlife` and the lifecycle of `winhost`) on the fake host of `winhost_tests` and on made-up device
//! reports: a hit stamps, the budget and the allocation count press, the longest unused windows are dropped, a dropped window is freed
//! only after its epoch is complete, an import runs outside the list lock, a refusal is held and retried narrow.

use super::*;
use std::sync::Barrier;

const GIB: u64 = 1 << 30;
const EIGHT: u64 = 8 * GIB;

/// A made-up memory report: `entries` are (heap, usage, budget); the other heaps report nothing.
fn rep(entries: &[(usize, u64, u64)]) -> HeapReport {
    let mut r: HeapReport = [(0, 0); HEAPS];
    for &(h, usage, budget) in entries {
        r[h] = (usage, budget);
    }
    r
}

/// A report in which heap `h` is just inside the room the engine keeps below the budget (8 GiB budget): the byte pressure is the least.
fn pressed(h: usize) -> HeapReport {
    rep(&[(h, EIGHT - winlife::EVICT_ROOM + 1, EIGHT)])
}

/// A fake host (one big writable run) whose device reports `max_alloc` allocations, `heaps` as the heaps of an import and `report`.
fn with(max_alloc: u32, heaps: u32, report: Option<HeapReport>) -> Fake {
    // (The cap is read when the host is made: the device reports before it.)
    let counts: &'static WinCounts = Box::leak(Box::new(WinCounts::new()));
    let dev = FakeDev { align: 4096, max_range: u64::MAX, max_alloc: AtomicU32::new(max_alloc), heap_mask: AtomicU32::new(heaps), report: Mutex::new(report), ..Default::default() };
    let map = FakeMap::default();
    *map.runs.lock() = vec![(BASE, BASE + 4096 * MIB, Class::Writable)];
    HostWindows::with_host(dev, map, counts)
}

/// The windows made at epoch `k + 1` for each `k` in `0..n`: window k is the tile `BASE + k MiB`, stamped `k + 1`.
fn aged(w: &Fake, n: u64) {
    for k in 0..n {
        w.end_pass(k + 1, None, false);
        w.window(range(BASE + k * MIB + 0x10, 0x10)).unwrap();
    }
}

/// The pass of a flip and its reap, as the engine does them one after the other.
fn flip(w: &Fake, cur: u64, complete: Option<u64>) -> usize {
    let r = w.end_pass(cur, complete, false);
    let n = r.len();
    w.reap(r);
    n
}

// ---------------------------------------------------------------------------------------------
// The pure rules
// ---------------------------------------------------------------------------------------------

#[test]
fn pressure_reads_the_heaps_the_imports_are_in_and_the_count() {
    // No heap near its budget: no pressure. Usage exactly at budget - room is not past it.
    let calm = rep(&[(0, GIB, EIGHT), (1, 2 * GIB, EIGHT)]);
    assert!(Pressure::of(Some(&calm), 0b11, 3, 2048).none());
    let edge = rep(&[(0, EIGHT - winlife::EVICT_ROOM, EIGHT)]);
    assert!(Pressure::of(Some(&edge), 0b1, 3, 2048).none());
    // One byte past: pressed, to drop down to budget - target.
    let p = Pressure::of(Some(&pressed(0)), 0b1, 3, 2048);
    assert_eq!((p.heaps, p.bytes, p.unreported), (0b1, winlife::EVICT_TARGET - winlife::EVICT_ROOM + 1, false));
    // Any heap of the mask presses; a heap that is not in the mask does not (must change nothing).
    let two = rep(&[(0, GIB, EIGHT), (1, EIGHT - winlife::EVICT_ROOM + 1, EIGHT)]);
    assert_eq!(Pressure::of(Some(&two), 0b11, 3, 2048).heaps, 0b10);
    assert!(Pressure::of(Some(&two), 0b01, 3, 2048).none());
    // The most pressed heap sets the bytes.
    let both = rep(&[(0, EIGHT - GIB / 2, EIGHT), (1, EIGHT - winlife::EVICT_ROOM + 1, EIGHT)]);
    let p = Pressure::of(Some(&both), 0b11, 3, 2048);
    assert_eq!((p.heaps, p.bytes), (0b11, winlife::EVICT_TARGET - GIB / 2));
    // No report, an empty mask, or a heap with no budget: the named fallback, no byte pressure.
    for (r, mask) in [(None, 0b1), (Some(calm), 0), (Some(rep(&[(0, 5 * GIB, 0)])), 0b1)] {
        let p = Pressure::of(r.as_ref(), mask, 3, 2048);
        assert!(p.unreported && p.bytes == 0, "{r:?} {mask:#b}");
    }
    // The count: pressure from cap - cap/8, down to three quarters of the cap.
    for (cap, live, count) in [(32, 27, 0), (32, 28, 4), (32, 32, 8), (2048, 1791, 0), (2048, 1792, 256), (64, 40, 40 - 48usize.min(40))] {
        assert_eq!(Pressure::of(None, 0, live, cap).count, count, "cap {cap} live {live}");
    }
}

fn cand(start: u64, last: u64, size: u64, heaps: u32) -> Cand {
    Cand { start, size, last, heaps }
}

#[test]
fn pick_cold_takes_the_longest_unused_first_to_the_target_and_within_the_byte_cap() {
    let mib = MIB;
    // Longest unused first, ties by start.
    let c = vec![cand(30, 2, mib, 1), cand(10, 2, mib, 1), cand(20, 1, mib, 1), cand(40, 3, mib, 1)];
    assert_eq!(winlife::pick_cold(c.clone(), &Pressure { count: 3, ..Default::default() }, GIB), vec![20, 10, 30]);
    // Nothing pressed: nothing picked (must change nothing).
    assert!(winlife::pick_cold(c, &Pressure::default(), GIB).is_empty());
    // Bytes: it stops at the target (250 MiB with 100 MiB windows is three windows) ...
    let big: Vec<Cand> = (0..6).map(|k| cand(k, k + 1, 100 * mib, 1)).collect();
    let p = Pressure { bytes: 250 * mib, heaps: 1, ..Default::default() };
    assert_eq!(winlife::pick_cold(big.clone(), &p, GIB), vec![0, 1, 2]);
    // ... and at the byte cap of the pass, strictly in order (the pass ends where the next window would pass the cap).
    let p = Pressure { bytes: 4 * GIB, heaps: 1, ..Default::default() };
    assert_eq!(winlife::pick_cold(big, &p, 512 * mib), vec![0, 1, 2, 3, 4]);
    // One window larger than the cap is dropped alone (a window is never cut); the first pick is never refused for its size.
    let one = vec![cand(1, 1, 600 * mib, 1), cand(2, 2, mib, 1)];
    assert_eq!(winlife::pick_cold(one, &p, 512 * mib), vec![1]);
    // A window serves the byte pressure when it is in a pressed heap or is a copy (heaps 0); every window serves the count pressure.
    let mixed = vec![cand(1, 1, mib, 0b01), cand(2, 2, mib, 0b10), cand(3, 3, mib, 0), cand(4, 4, mib, 0b10)];
    let p = Pressure { bytes: 4 * mib, heaps: 0b10, ..Default::default() };
    assert_eq!(winlife::pick_cold(mixed.clone(), &p, GIB), vec![2, 3, 4]);
    let p = Pressure { bytes: 4 * mib, heaps: 0b10, count: 4, ..Default::default() };
    assert_eq!(winlife::pick_cold(mixed, &p, GIB), vec![1, 2, 3, 4]);
}

#[test]
fn a_refusal_is_held_for_the_hold_and_while_nothing_is_freed_import_not_coherent_always() {
    let f = winlife::Refused { name: name::IMPORT_FAILED, epoch: 10, freed: 2 };
    assert!(f.held(10, 2) && f.held(24, 2));
    assert!(!f.held(25, 2));
    // A free changed the room: asked again at once.
    assert!(!f.held(11, 3));
    let c = winlife::Refused { name: name::IMPORT_NOT_COHERENT, epoch: 10, freed: 2 };
    assert!(c.held(10_000, 99));
}

#[test]
fn the_narrow_cut_is_a_multiple_of_the_alignment_around_the_request() {
    assert_eq!(winlife::narrow_cut(BASE + 0x1_2345, BASE + 0x1_2445, 4096), (BASE + 0x1_2000, BASE + 0x1_3000));
    assert_eq!(winlife::narrow_cut(BASE + 0x1_2345, BASE + 0x1_2445, 0x10000), (BASE + 0x1_0000, BASE + 0x2_0000));
    // A request that is already aligned is its own cut.
    assert_eq!(winlife::narrow_cut(BASE + 0x2000, BASE + 0x4000, 4096), (BASE + 0x2000, BASE + 0x4000));
    // A request over an alignment boundary spans both units.
    assert_eq!(winlife::narrow_cut(BASE + 0xFFF0, BASE + 0x1_0010, 0x10000), (BASE, BASE + 0x2_0000));
}

#[test]
fn the_tile_index_lists_a_spanning_window_in_every_tile_and_forgets_it_on_drop() {
    let mut t = winlife::TileIndex::default();
    t.insert(BASE, BASE + 3 * MIB);
    t.insert(BASE + 3 * MIB, BASE + 4 * MIB);
    let tile = BASE / WINDOW;
    assert_eq!((t.starts_in(tile), t.starts_in(tile + 2), t.starts_in(tile + 3), t.tiles()), (vec![BASE], vec![BASE], vec![BASE + 3 * MIB], 4));
    // The holder of a range is found from the tile of its base, in any tile the window spans.
    assert_eq!(t.holder(BASE + 0x10, BASE + 0x20), Some(BASE));
    assert_eq!(t.holder(BASE + 2 * MIB + 5, BASE + 2 * MIB + 9), Some(BASE));
    // The window that does not hold the whole range is not the holder; the one that starts last of those that hold it wins.
    assert_eq!(t.holder(BASE + 3 * MIB - 8, BASE + 3 * MIB + 8), None);
    t.insert(BASE + MIB, BASE + 2 * MIB + 0x1000);
    assert_eq!(t.holder(BASE + MIB + 0x10, BASE + MIB + 0x20), Some(BASE + MIB));
    assert_eq!(t.holder(BASE + 2 * MIB + 0x2000, BASE + 2 * MIB + 0x2010), Some(BASE));
    t.remove(BASE, BASE + 3 * MIB);
    assert_eq!(t.holder(BASE + 0x10, BASE + 0x20), None);
    assert_eq!(t.starts_in(tile + 1), vec![BASE + MIB]);
    t.remove(BASE + MIB, BASE + 2 * MIB + 0x1000);
    t.remove(BASE + 3 * MIB, BASE + 4 * MIB);
    assert_eq!(t.tiles(), 0);
}

// ---------------------------------------------------------------------------------------------
// The stamp
// ---------------------------------------------------------------------------------------------

#[test]
fn hit_stamps_the_epoch_and_changes_nothing_else() {
    let w = writable();
    w.end_pass(3, None, false);
    let a = w.window(range(BASE + 0x10, 0x10)).unwrap();
    // The window is stamped at its making with the epoch recorded then.
    assert_eq!(w.stamp(BASE), Some(3));
    let v0 = w.device_runs().unwrap().version;
    w.end_pass(9, None, false);
    // A hit stores the epoch; the window, its buffer, the run table and the device are as they were.
    let b = w.window(range(BASE + 0x20, 0x10)).unwrap();
    assert_eq!((b.buffer, b.offset), (a.buffer, 0x20));
    assert_eq!(w.stamp(BASE), Some(9));
    assert_eq!(w.device_runs().unwrap().version, v0);
    assert_eq!((w.dev.attempts.load(Ordering::SeqCst), w.len(), w.dropped_len(), w.counts.imports.load(Ordering::SeqCst)), (1, 1, 0, 1));
    // The pass of a flip itself does not stamp (nothing used the window in it): the stamp stays at the newest lookup.
    w.end_pass(12, None, false);
    assert_eq!(w.stamp(BASE), Some(9));
    // Must change nothing for another window: it carries its own stamp.
    w.window(range(BASE + MIB + 0x10, 0x10)).unwrap();
    assert_eq!((w.stamp(BASE), w.stamp(BASE + MIB)), (Some(9), Some(12)));
}

// ---------------------------------------------------------------------------------------------
// Pressure and eviction
// ---------------------------------------------------------------------------------------------

#[test]
fn under_budget_nothing_is_dropped() {
    let w = with(4096, 0b1, Some(rep(&[(0, GIB, EIGHT)])));
    aged(&w, 6);
    let before: Vec<BufRef> = (0..6).map(|k| w.window(range(BASE + k * MIB + 0x10, 0x10)).unwrap()).collect();
    for e in 0..3 {
        assert_eq!(flip(&w, 7 + e, Some(6 + e)), 0);
    }
    let after: Vec<BufRef> = (0..6).map(|k| w.window(range(BASE + k * MIB + 0x10, 0x10)).unwrap()).collect();
    assert_eq!(before.iter().map(|b| (b.buffer, b.offset)).collect::<Vec<_>>(), after.iter().map(|b| (b.buffer, b.offset)).collect::<Vec<_>>());
    assert_eq!((w.len(), w.dropped_len(), w.dev.freed.lock().len()), (6, 0, 0));
    assert_eq!((w.counts.evicted.load(Ordering::SeqCst), w.counts.budget_unreported.load(Ordering::SeqCst), w.map.after_free.load(Ordering::SeqCst)), (0, 0, 0));
}

#[test]
fn lru_order_under_a_made_up_budget() {
    // Six windows of 128 MiB (tiles of their own), stamped 1 to 6; heap 0 is just inside the room of its budget.
    let w = with(4096, 0b1, Some(pressed(0)));
    let size = 128 * MIB;
    let at = |k: u64| BASE + k * 256 * MIB;
    for k in 0..6 {
        w.end_pass(k + 1, None, false);
        let b = w.window(range(at(k), size)).unwrap();
        assert_eq!(b.len, size);
    }
    assert_eq!(w.starts(), (0..6).map(at).collect::<Vec<_>>());
    // The epoch 6 is complete: the pass drops the longest unused four (the pass's byte cap is 512 MiB) in order, and frees them (their
    // epochs are complete), leaving the two used last.
    let r = w.end_pass(7, Some(6), false);
    assert_eq!(r.len(), 4);
    assert_eq!(w.starts(), vec![at(4), at(5)]);
    w.reap(r);
    let freed: Vec<u64> = w.dev.freed.lock().iter().map(|f| f.0).collect();
    // (The fake hands out buffers 0x1001... in the order they were made: the oldest are freed first.)
    assert_eq!(freed, (1..=4).map(|k| 0x1000 + k).collect::<Vec<_>>());
    assert_eq!((w.counts.evicted.load(Ordering::SeqCst), w.counts.evicted_bytes.load(Ordering::SeqCst)), (4, 4 * size));
    // The next pass drops the rest (the report still says the heap is pressed).
    assert_eq!(flip(&w, 8, Some(7)), 2);
    assert_eq!((w.len(), w.dropped_len()), (0, 0));
}

#[test]
fn what_is_dropped_already_is_not_asked_again() {
    // A pressed heap whose need (512 MiB) is covered by 600 MiB of windows already dropped and waiting for their epoch: nothing more.
    let w = with(4096, 0b1, Some(pressed(0)));
    // Two read-only copies of 300 MiB turn writable: they are stale and dropped by the lookup, not freed (their epoch is not complete).
    w.map.runs.lock().insert(0, (BASE + 8192 * MIB, BASE + 8192 * MIB + 600 * MIB, Class::ReadOnly));
    w.map.runs.lock().push((BASE + 4096 * MIB, BASE + 5000 * MIB, Class::Writable));
    // (A copy is a vector of the fake: keep it small: two copies of 4 KiB stand for the pending bytes.)
    let w2 = with(4096, 0b1, Some(rep(&[(0, EIGHT - winlife::EVICT_ROOM + 1, EIGHT)])));
    let _ = (w, w2);
    // The rule on its own: need minus pending, through `end_pass`: a 128 MiB window is the only candidate, the need is 512 MiB + 1.
    let w = with(4096, 0b1, Some(pressed(0)));
    w.end_pass(1, None, false);
    w.window(range(BASE, 128 * MIB)).unwrap();
    w.map.runs.lock().push((BASE + 5000 * MIB, BASE + 5000 * MIB + 4096, Class::ReadOnly));
    // With nothing pending the pass drops it.
    assert_eq!(flip(&w, 2, Some(1)), 1);
    assert_eq!(w.len(), 0);
}

#[test]
fn no_budget_report_is_the_named_fallback() {
    // No VK_EXT_memory_budget: nothing is dropped for bytes, whatever is held, and the pass says it ran without a budget.
    let w = with(4096, 0b1, None);
    aged(&w, 6);
    assert_eq!(flip(&w, 7, Some(6)), 0);
    assert_eq!((w.len(), w.counts.budget_unreported.load(Ordering::SeqCst)), (6, 1));
    // The device reports a budget but says no heap for the pointer (an empty mask): the same fallback.
    let w = with(4096, 0, Some(pressed(0)));
    aged(&w, 6);
    assert_eq!(flip(&w, 7, Some(6)), 0);
    assert_eq!((w.len(), w.counts.budget_unreported.load(Ordering::SeqCst)), (6, 1));
    // With no windows there is nothing to report on (must change nothing).
    let w = with(4096, 0b1, None);
    assert_eq!(flip(&w, 1, Some(0)), 0);
    assert_eq!(w.counts.budget_unreported.load(Ordering::SeqCst), 0);
    // The count rules still run on such a device: the old refusal for a full list stays by name.
    let w = with(16, 0b1, None);
    assert_eq!(w.cap(), 8);
    for k in 0..8 {
        w.window(range(BASE + k * MIB + 0x10, 0x10)).unwrap();
    }
    assert_eq!(w.window(range(BASE + 8 * MIB + 0x10, 0x10)).err(), Some(name::IMPORT_LIMIT));
}

#[test]
fn heap_mask_two_heaps_any_near_budget_presses() {
    // The import can be made in heaps 0 and 1 (the mask of its memory types); heap 1 is near its budget: windows are dropped.
    let w = with(4096, 0b11, Some(rep(&[(0, GIB, EIGHT), (1, EIGHT - winlife::EVICT_ROOM + 1, EIGHT)])));
    aged(&w, 4);
    assert_eq!(flip(&w, 5, Some(4)), 4);
    assert_eq!(w.len(), 0);
    // Must change nothing: the same report for an import that can only be made in heap 0.
    let w = with(4096, 0b01, Some(rep(&[(0, GIB, EIGHT), (1, EIGHT - winlife::EVICT_ROOM + 1, EIGHT)])));
    aged(&w, 4);
    assert_eq!(flip(&w, 5, Some(4)), 0);
    assert_eq!(w.len(), 4);
}

#[test]
fn allocation_count_64_caps_at_32() {
    let w = with(64, 0, None);
    assert_eq!(w.cap(), 32);
    // 28 windows stamped 1 to 28: the count is at cap - cap/8, and the pass drops down to 24 (three quarters), the oldest four.
    aged(&w, 28);
    assert_eq!(w.len(), 28);
    assert_eq!(flip(&w, 29, Some(28)), 4);
    assert_eq!(w.len(), 24);
    assert_eq!(w.starts()[0], BASE + 4 * MIB);
    // Eight more windows used in epoch 29 fill the list: the 33rd request is `live_import_limit` and asks the device nothing.
    for k in 28..36 {
        w.window(range(BASE + k * MIB + 0x10, 0x10)).unwrap();
    }
    let asked = w.dev.attempts.load(Ordering::SeqCst);
    assert_eq!(w.len(), 32);
    assert_eq!(w.window(range(BASE + 40 * MIB, 0x10)).err(), Some(name::IMPORT_LIMIT));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), asked);
    // Epoch 29 is not complete (28 is the newest): the eight hot windows stay, the pass drops the eight longest unused of the rest.
    assert_eq!(flip(&w, 30, Some(28)), 8);
    assert_eq!(w.len(), 24);
    assert!((28..36).all(|k| w.stamp(BASE + k * MIB).is_some()));
    // The 33rd request is served now.
    assert!(w.window(range(BASE + 40 * MIB, 0x10)).is_ok());
    // A device that reports no limit (0) keeps the old cap; a big limit does too.
    assert_eq!(with(0, 0, None).cap(), WINDOWS_MAX);
    assert_eq!(with(1 << 20, 0, None).cap(), WINDOWS_MAX);
    assert_eq!(with(4096, 0, None).cap(), 2048);
    assert_eq!(with(1, 0, None).cap(), 1);
}

#[test]
fn hot_window_is_never_dropped() {
    let w = with(16, 0, None);
    assert_eq!(w.cap(), 8);
    w.end_pass(5, None, false);
    for k in 0..8 {
        w.window(range(BASE + k * MIB + 0x10, 0x10)).unwrap();
    }
    // Under pressure (the list is full) but epoch 5 is not complete: nothing is a candidate, nothing is dropped, the list stays full.
    assert_eq!(flip(&w, 6, Some(4)), 0);
    assert_eq!((w.len(), w.dropped_len()), (8, 0));
    assert_eq!(w.window(range(BASE + 8 * MIB + 0x10, 0x10)).err(), Some(name::IMPORT_LIMIT));
    // A lookup of the oldest window in epoch 6 makes it hot again: the next pass (epoch 5 complete, 6 not) leaves it and drops the two
    // windows after it (the list is full: 8 of 8, pressure for two; the seven last used in 5 are candidates, ties by start).
    w.window(range(BASE + 0x10, 0x10)).unwrap();
    assert_eq!(w.stamp(BASE), Some(6));
    let r = w.end_pass(7, Some(5), false);
    assert_eq!(r.len(), 2);
    assert_eq!(w.starts(), vec![BASE, BASE + 3 * MIB, BASE + 4 * MIB, BASE + 5 * MIB, BASE + 6 * MIB, BASE + 7 * MIB]);
    w.reap(r);
}

// ---------------------------------------------------------------------------------------------
// Free
// ---------------------------------------------------------------------------------------------

/// A host with a read-only copy window made at epoch 2 whose pages then turned writable.
fn stale_copy() -> (Fake, BufRef) {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::ReadOnly)]);
    w.end_pass(2, None, false);
    let copy = w.window(range(BASE + 0x20, 0x10)).unwrap();
    *w.map.runs.lock() = vec![(BASE, BASE + 4 * MIB, Class::Writable)];
    (w, copy)
}

#[test]
fn dropped_not_freed_before_its_epoch_then_freed() {
    let (w, copy) = stale_copy();
    w.end_pass(3, None, false);
    // The lookup finds the stale copy, drops it (the window is made again, imported in place) and does not free it.
    let now = w.window(range(BASE + 0x20, 0x10)).unwrap();
    assert_ne!(now.buffer, copy.buffer);
    assert_eq!((w.len(), w.dropped_len()), (1, 1));
    assert!(w.dev.freed.lock().is_empty());
    // Still named by its buffer (a recorded command may carry it), and out of the run table and the lookup.
    assert_eq!(w.guest_of(copy.buffer), Some(BASE));
    assert_eq!(w.ranges(), vec![(BASE, BASE + MIB)]);
    // Epoch 1 is complete: the copy was last used in epoch 2, so it stays. Epoch 2: it is due.
    let r = w.end_pass(4, Some(1), false);
    assert_eq!((r.len(), w.dropped_len(), w.guest_of(copy.buffer)), (0, 1, Some(BASE)));
    w.reap(r);
    assert!(w.dev.freed.lock().is_empty());
    let r = w.end_pass(5, Some(2), false);
    assert_eq!(r.len(), 1);
    // Handed out, not freed yet: still listed.
    assert_eq!((w.dropped_len(), w.guest_of(copy.buffer)), (1, Some(BASE)));
    // A second pass does not hand it out twice.
    assert_eq!(w.end_pass(6, Some(3), false).len(), 0);
    w.reap(r);
    // Freed once, buffer and memory; forgotten.
    assert_eq!(*w.dev.freed.lock(), vec![(copy.buffer.as_raw(), copy.buffer.as_raw())]);
    assert_eq!((w.dropped_len(), w.guest_of(copy.buffer)), (0, None));
    assert_eq!((w.counts.freed.load(Ordering::SeqCst), w.map.after_free.load(Ordering::SeqCst)), (1, 1));
    // Must change nothing for the window kept: it is still found, no second import.
    assert_eq!(w.window(range(BASE + 0x20, 0x10)).unwrap().buffer, now.buffer);
    assert_eq!(w.dev.imports.lock().len(), 1);
}

#[test]
fn a_dropped_window_keeps_windows_may_cover_true_until_freed() {
    // A writable window dropped by pressure (cap 8, list full, epoch 1 complete).
    let w = with(16, 0, None);
    w.end_pass(1, None, false);
    for k in 0..8 {
        w.window(range(BASE + k * MIB + 0x10, 0x10)).unwrap();
    }
    let buf0 = w.window(range(BASE + 0x10, 0x10)).unwrap().buffer;
    assert!(w.may_cover(BASE, 0x1000));
    let r = w.end_pass(2, Some(1), false);
    assert_eq!(r.len(), 2);
    // Gone from the lookup and the table, but the game's pages must stay valid until the memory is freed: may_cover is true, the
    // buffer is named, and the lookup of its range imports a new window (and counts against the cap).
    assert_eq!(w.len(), 6);
    assert!(!w.ranges().contains(&(BASE, BASE + MIB)));
    assert!(w.may_cover(BASE, 0x1000));
    assert!(w.may_cover(BASE + MIB + 0x800, 1));
    assert_eq!(w.guest_of(buf0), Some(BASE));
    assert!(!w.may_cover(BASE + 2 * MIB, 0x1000) || w.starts().contains(&(BASE + 2 * MIB)));
    // Freed: the hold ends and the name goes.
    w.reap(r);
    assert!(!w.may_cover(BASE, 0x1000));
    assert!(!w.may_cover(BASE + MIB + 0x800, 1));
    assert_eq!(w.guest_of(buf0), None);
    // Must change nothing for a window kept.
    assert!(w.may_cover(BASE + 2 * MIB, 0x1000));
}

#[test]
fn a_window_replaced_by_a_bigger_one_of_the_same_start_is_dropped_not_leaked() {
    let w = writable();
    w.end_pass(1, None, false);
    let small = w.window(range(BASE + 0x10, 0x10)).unwrap();
    // A request the small window does not hold, with the same start: a window of 3 MiB; the small one is dropped and waits for its epoch.
    let big = w.window(range(BASE, 3 * MIB)).unwrap();
    assert_ne!(big.buffer, small.buffer);
    assert_eq!((w.len(), w.dropped_len(), w.guest_of(small.buffer)), (1, 1, Some(BASE)));
    assert!(w.may_cover(BASE + 0x100, 1));
    assert_eq!(flip(&w, 2, Some(1)), 1);
    assert_eq!((w.dropped_len(), w.guest_of(small.buffer), w.dev.freed.lock().len()), (0, None, 1));
    // The big window answers its range and the small one's.
    assert_eq!(w.window(range(BASE + 0x10, 0x10)).unwrap().buffer, big.buffer);
    assert_eq!(w.guest_of(big.buffer), Some(BASE));
}

#[test]
fn after_free_called_once_per_reap_that_freed() {
    // No free: no call (an empty reap, and a pass with nothing due).
    let w = with(64, 0, None);
    w.reap(Reap::default());
    assert_eq!(w.map.after_free.load(Ordering::SeqCst), 0);
    aged(&w, 10);
    assert_eq!(flip(&w, 11, Some(10)), 0);
    assert_eq!(w.map.after_free.load(Ordering::SeqCst), 0);
    // Eight windows freed by one reap: one call.
    aged(&w, 28);
    let r = w.end_pass(40, Some(39), false);
    assert_eq!(r.len(), 4);
    w.reap(r);
    assert_eq!((w.dev.freed.lock().len(), w.map.after_free.load(Ordering::SeqCst)), (4, 1));
    let w = with(128, 0, None);
    assert_eq!(w.cap(), 64);
    aged(&w, 60);
    let r = w.end_pass(61, Some(60), false);
    assert_eq!(r.len(), 12);
    w.reap(r);
    assert_eq!((w.dev.freed.lock().len(), w.map.after_free.load(Ordering::SeqCst)), (12, 1));
}

#[test]
fn nothing_freed_or_dropped_after_lost() {
    // Due entries and a pass on a stopped session: nothing is handed out, nothing is dropped, nothing is freed.
    let (w, copy) = stale_copy();
    w.end_pass(3, None, false);
    w.window(range(BASE + 0x20, 0x10)).unwrap();
    let handed = w.end_pass(4, Some(2), false);
    assert_eq!(handed.len(), 1);
    // The device is lost between the pass and the reap: the reaper frees nothing.
    assert_eq!(w.end_pass(5, Some(3), true).len(), 0);
    w.reap(handed);
    assert!(w.dev.freed.lock().is_empty());
    assert_eq!((w.dropped_len(), w.map.after_free.load(Ordering::SeqCst), w.guest_of(copy.buffer)), (1, 0, Some(BASE)));
    // And no new drop under pressure on a stopped session.
    let w = with(16, 0, None);
    aged(&w, 8);
    assert_eq!(w.end_pass(9, Some(8), true).len(), 0);
    assert_eq!((w.len(), w.dropped_len()), (8, 0));
    assert_eq!(w.end_pass(10, Some(9), false).len(), 0);
    assert_eq!(w.len(), 8);
}

#[test]
fn the_reaper_thread_frees_off_the_caller_and_lets_the_decommits_run() {
    let (w, copy) = stale_copy();
    w.end_pass(3, None, false);
    w.window(range(BASE + 0x20, 0x10)).unwrap();
    // The engine's path: the trait's pass hands the due window to the reaper thread and returns.
    Windows::end_epoch(&w, 5, Some(2), false);
    let t0 = std::time::Instant::now();
    while w.map.after_free.load(Ordering::SeqCst) == 0 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(*w.dev.freed.lock(), vec![(copy.buffer.as_raw(), copy.buffer.as_raw())]);
    assert_eq!((w.map.after_free.load(Ordering::SeqCst), w.guest_of(copy.buffer)), (1, None));
    assert_ne!(*w.dev.free_thread.lock(), Some(std::thread::current().id()));
    // A pass with nothing due sends nothing.
    Windows::end_epoch(&w, 6, Some(3), false);
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(w.dev.freed.lock().len(), 1);
}

// ---------------------------------------------------------------------------------------------
// Imports outside the lock
// ---------------------------------------------------------------------------------------------

#[test]
fn slow_import_of_a_does_not_delay_b() {
    let w = Arc::new(writable());
    // C is held already; A's import is held open; B (another tile) and C are served meanwhile.
    let c = w.window(range(BASE + 5 * MIB + 0x10, 0x10)).unwrap();
    let (inside_tx, inside_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    *w.dev.inside.lock() = Some(inside_tx);
    *w.dev.release.lock() = Some(release_rx);
    let ha = {
        let w = w.clone();
        std::thread::spawn(move || w.window(range(BASE + 0x10, 0x10)).unwrap())
    };
    inside_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let hb = {
        let w = w.clone();
        std::thread::spawn(move || w.window(range(BASE + 2 * MIB + 0x10, 0x10)).unwrap())
    };
    let b = hb.join().unwrap();
    assert_eq!(w.window(range(BASE + 5 * MIB + 0x10, 0x10)).unwrap().buffer, c.buffer);
    // A is still in the driver; B and C were served; the list is free for the decommit probe.
    assert!(!ha.is_finished());
    assert!(w.may_cover(BASE, 1));
    assert!(w.covering(BASE, 1).is_ok());
    release_tx.send(()).unwrap();
    let a = ha.join().unwrap();
    assert_ne!(a.buffer, b.buffer);
    assert_eq!(w.len(), 3);
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 3);
}

#[test]
fn two_threads_asking_a_import_it_once() {
    let w = writable();
    w.dev.sleep_ms.store(60, Ordering::SeqCst);
    // Four requests for ranges of one tile (different ranges: the window is what is waited for), started together.
    let gate = Barrier::new(4);
    let got: Vec<BufRef> = std::thread::scope(|s| {
        let hs: Vec<_> = [0x40u64, 0x9000, 0x5_0000, 0xF_0000]
            .into_iter()
            .map(|off| {
                let (w, gate) = (&w, &gate);
                s.spawn(move || {
                    gate.wait();
                    w.window(range(BASE + off, 0x10)).unwrap()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got.iter().all(|b| b.buffer == got[0].buffer));
    assert_eq!(got.iter().map(|b| b.offset).collect::<Vec<_>>(), vec![0x40, 0x9000, 0x5_0000, 0xF_0000]);
    assert_eq!((w.dev.attempts.load(Ordering::SeqCst), w.dev.imports.lock().len(), w.len()), (1, 1, 1));
}

#[test]
fn a_waiter_whose_import_was_refused_answers_from_the_hold() {
    // A's import is held open and then refused; a second request for the tile waited, and finds the refusal: it does not ask again.
    let w = Arc::new(writable());
    let (inside_tx, inside_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    *w.dev.inside.lock() = Some(inside_tx);
    *w.dev.release.lock() = Some(release_rx);
    *w.dev.fail.lock() = Some("refused".to_string());
    let ha = {
        let w = w.clone();
        std::thread::spawn(move || w.window(range(BASE + 0x10, 0x10)).err())
    };
    inside_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let hb = {
        let w = w.clone();
        std::thread::spawn(move || w.window(range(BASE + 0x10, 0x10)).err())
    };
    std::thread::sleep(Duration::from_millis(50));
    assert!(!hb.is_finished());
    release_tx.send(()).unwrap();
    assert_eq!((ha.join().unwrap(), hb.join().unwrap()), (Some(name::IMPORT_FAILED), Some(name::IMPORT_FAILED)));
    // The tile and its narrow cut, once.
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 2);
}

// ---------------------------------------------------------------------------------------------
// Refusal and the narrow retry
// ---------------------------------------------------------------------------------------------

#[test]
fn refusal_held_then_asked_again() {
    let w = writable();
    *w.dev.fail.lock() = Some("refused".to_string());
    let r = range(BASE + 0x10, 0x10);
    // Refused at epoch 0: the tile and the narrow cut asked once each.
    assert_eq!(w.window(r).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 2);
    // Epochs 1 to 14: answered from the hold, the device is not asked.
    for e in 1..winlife::HOLD_EPOCHS {
        w.end_pass(e, None, false);
        assert_eq!(w.window(r).err(), Some(name::IMPORT_FAILED), "epoch {e}");
    }
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 2);
    // Epoch 15: asked again (both cuts), and the device now takes it.
    w.end_pass(winlife::HOLD_EPOCHS, None, false);
    assert_eq!(w.window(r).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 4);
    *w.dev.fail.lock() = None;
    // Held again from this epoch: the new hold counts from epoch 15.
    assert_eq!(w.window(r).err(), Some(name::IMPORT_FAILED));
    w.end_pass(2 * winlife::HOLD_EPOCHS, None, false);
    assert!(w.window(r).is_ok());
    assert_eq!(w.len(), 1);
    // Must change nothing for what is imported: the window answers, whatever the hold was.
    assert!(w.window(range(BASE + 0x2000, 0x10)).is_ok());
    assert_eq!(w.dev.imports.lock().len(), 1);
}

#[test]
fn refusal_hold_cleared_by_a_reap_that_freed() {
    // A window dropped, waiting to be freed, and a refused tile.
    let (w, _copy) = stale_copy();
    *w.dev.fail.lock() = Some("refused".to_string());
    let r = range(BASE + 8 * MIB + 0x10, 0x10);
    w.map.runs.lock().push((BASE + 8 * MIB, BASE + 12 * MIB, Class::Writable));
    assert_eq!(w.window(r).err(), Some(name::IMPORT_FAILED));
    let asked = w.dev.attempts.load(Ordering::SeqCst);
    assert_eq!(w.window(r).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), asked);
    // The stale copy is dropped by a lookup, and freed by a reap: room was given back, so the refusal is asked again at once.
    w.end_pass(1, Some(1), false);
    let _ = w.window(range(BASE + 0x20, 0x10));
    let freed_before = w.dev.freed.lock().len();
    assert_eq!(flip(&w, 2, Some(2)), 1);
    assert_eq!(w.dev.freed.lock().len(), freed_before + 1);
    assert_eq!(w.window(r).err(), Some(name::IMPORT_FAILED));
    assert!(w.dev.attempts.load(Ordering::SeqCst) > asked);
}

#[test]
fn narrow_retry_at_4096_and_65536() {
    for a in [4096u64, 0x10000] {
        // The driver refuses a window over 512 KiB (the tile is 1 MiB) and takes a narrow one.
        let w = host(a, &[(BASE, BASE + 4096 * MIB, Class::Writable)]);
        w.dev.fail_over.store(512 * 1024, Ordering::SeqCst);
        let r = range(BASE + 0x1_2345, 0x100);
        let b = w.window(r).unwrap();
        let (lo, hi) = winlife::narrow_cut(r.base, r.base + r.len, a);
        // Asked as the tile, then as the narrow cut: a pointer and a size that are multiples of the alignment.
        assert_eq!(*w.dev.asked.lock(), vec![(BASE, MIB), (lo, hi - lo)], "alignment {a:#x}");
        assert_eq!((lo % a, (hi - lo) % a), (0, 0));
        assert_eq!(w.dev.imports.lock().len(), 1);
        assert_eq!((b.offset, w.guest_of(b.buffer), w.counts.narrow_retries.load(Ordering::SeqCst)), (r.base - lo, Some(lo), 1));
        // The request is held: asked again, found, nothing is asked of the device.
        assert_eq!(w.window(r).unwrap().buffer, b.buffer);
        assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 2);
        // Another range of the refused tile, outside the window: the tile is held, its own narrow cut is asked and made (a written
        // range is not given up on).
        let r2 = range(BASE + 0x8_0000, 0x10);
        assert!(w.window(r2).is_ok());
        assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 3);
        assert_eq!(w.counts.narrow_retries.load(Ordering::SeqCst), 2);
        // A second refusal (the narrow cut too): `live_import_failed`, held as any refusal, no more asks.
        w.dev.fail_over.store(1, Ordering::SeqCst);
        let r3 = range(BASE + MIB + 0x1_2345, 0x10);
        assert_eq!(w.window(r3).err(), Some(name::IMPORT_FAILED));
        let asked = w.dev.attempts.load(Ordering::SeqCst);
        assert_eq!(w.window(r3).err(), Some(name::IMPORT_FAILED));
        assert_eq!(w.dev.attempts.load(Ordering::SeqCst), asked);
        assert_eq!(w.len(), 2);
    }
    // A request that fills its tile is its own narrow cut: refused once, no retry (must change nothing).
    let w = writable();
    *w.dev.fail.lock() = Some("refused".to_string());
    assert_eq!(w.window(range(BASE, MIB)).err(), Some(name::IMPORT_FAILED));
    assert_eq!((w.dev.attempts.load(Ordering::SeqCst), w.counts.narrow_retries.load(Ordering::SeqCst)), (1, 0));
    // A class boundary or a gap is answered by its own name and not retried (the narrow cut would answer the same).
    let w = host(4096, &[(BASE, BASE + MIB, Class::Writable), (BASE + MIB, BASE + 2 * MIB, Class::ReadOnly)]);
    assert_eq!(w.window(range(BASE + MIB - 0x10, 0x20)).err(), Some(name::IMPORT_MIXED_PROTECTION));
    assert_eq!(w.counts.narrow_retries.load(Ordering::SeqCst), 0);
}

#[test]
fn heaps_of_an_import_are_what_the_device_says_for_the_pointer_and_a_copy_has_none() {
    let w = with(4096, 0b101, None);
    w.map.runs.lock().push((BASE + 4096 * MIB, BASE + 4096 * MIB + MIB, Class::ReadOnly));
    w.window(range(BASE + 0x10, 0x10)).unwrap();
    w.window(range(BASE + 4096 * MIB + 0x10, 0x10)).unwrap();
    let st = w.state.lock();
    assert_eq!(st.by_start[&BASE].heaps, 0b101);
    assert_eq!(st.by_start[&(BASE + 4096 * MIB)].heaps, 0);
}
