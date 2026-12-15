//! CP label state on the order thread. Taking a submission discovers producers even
//! for ops later dropped at a check. Only executing a write publishes a fresh value.

use crate::gpu::fx::Map;
use smallvec::SmallVec;
use std::collections::BTreeMap;

const SHIFT: u32 = 12;
const MASK: u64 = (1 << SHIFT) - 1;
const HISTORY_LIMIT: u32 = 1 << 18;
const HISTORY_BLOCK: usize = 256;
const HISTORY_EVENTS: usize = 6;

/// `w` records a CP write. `g` records differing guest memory at a sync.
#[derive(Clone, Copy, Default)]
pub(super) struct LabelEv {
    pub(super) kind: u8,
    pub(super) queue: u32,
    pub(super) value: u32,
    pub(super) flip: u64,
    pub(super) us: u64,
}

#[derive(Clone, Copy)]
pub(super) struct WriteStamp {
    pub(super) queue: u32,
    pub(super) flip: u64,
    pub(super) us: u64,
}

#[derive(Clone, Default)]
pub(super) struct HistorySlot {
    addr: u64,
    events: [LabelEv; HISTORY_EVENTS],
    next: u8,
    len: u8,
}

impl HistorySlot {
    fn push(&mut self, event: LabelEv) {
        self.events[self.next as usize] = event;
        self.next += 1;
        if self.next as usize == HISTORY_EVENTS {
            self.next = 0;
        }
        self.len = (self.len + 1).min(HISTORY_EVENTS as u8);
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &LabelEv> {
        let len = self.len as usize;
        let first = (self.next as usize + HISTORY_EVENTS - len) % HISTORY_EVENTS;
        (0..len).map(move |i| &self.events[(first + i) % HISTORY_EVENTS])
    }
}

#[derive(Default)]
struct History {
    // Grow in small blocks without relocating existing events.
    blocks: Vec<Box<[HistorySlot]>>,
    used: u32,
}

impl History {
    fn get(&self, addr: u64, slot: u32) -> Option<&HistorySlot> {
        let index = slot.wrapping_sub(1);
        if index >= self.used {
            return None;
        }
        let index = index as usize;
        let entry = &self.blocks[index / HISTORY_BLOCK][index % HISTORY_BLOCK];
        (entry.addr == addr).then_some(entry)
    }

    #[inline]
    fn record(&mut self, addr: u64, slot: &mut u32, event: LabelEv) {
        let index = slot.wrapping_sub(1);
        if index < self.used {
            let index = index as usize;
            let entry = &mut self.blocks[index / HISTORY_BLOCK][index % HISTORY_BLOCK];
            if entry.addr == addr {
                entry.push(event);
                return;
            }
        }

        *slot = self.insert(addr, event);
    }

    fn insert(&mut self, addr: u64, event: LabelEv) -> u32 {
        // The next new address at the cap drops every address's history.
        // Keep blocks for reuse. A stale index must match both bounds and address.
        if self.used == HISTORY_LIMIT {
            self.used = 0;
        }
        let index = self.used as usize;
        let block = index / HISTORY_BLOCK;
        if block == self.blocks.len() {
            self.blocks.push(vec![HistorySlot::default(); HISTORY_BLOCK].into_boxed_slice());
        }
        let entry = &mut self.blocks[block][index % HISTORY_BLOCK];
        entry.addr = addr;
        entry.next = 0;
        entry.len = 0;
        entry.push(event);
        self.used += 1;
        self.used
    }
}

#[derive(Default)]
struct Label {
    // In first-seen order for the blocked-queue diagnostics. Spill for more queues.
    writers: SmallVec<[u32; 4]>,
    value: Option<u32>,
    due: Option<u64>,
    history_slot: u32, // One plus the history index, or zero for no history.
    fresh: bool,
}

// The key is a byte offset, including the low two bits. At most 4096 starts
// can grow this table. Splitting a directory node moves only leaf handles.
type Leaf = Map<u16, Label>;

#[derive(Default)]
pub(super) struct Directory {
    pages: BTreeMap<u64, Leaf>,
    history: History,
}

fn offset(addr: u64) -> u16 {
    (addr & MASK) as u16
}

impl Directory {
    /// One directory search per page of dword starts. Never form an exclusive
    /// end address: the last dword may be at the top of the address space.
    fn visit(
        pages: &mut BTreeMap<u64, Leaf>,
        addr: u64,
        len: usize,
        mut f: impl FnMut(&mut Label, usize, u64),
    ) {
        let mut first = 0;
        while first < len {
            let start = addr + 4 * first as u64;
            let leaf = pages.entry(start >> SHIFT).or_default();
            let left = 1 + ((MASK - (start & MASK)) / 4) as usize;
            let end = first + left.min(len - first);
            for k in first..end {
                let a = addr + 4 * k as u64;
                f(leaf.entry(offset(a)).or_default(), k, a);
            }
            first = end;
        }
    }

    pub(super) fn take(&mut self, addr: u64, len: usize, queue: u32) {
        Self::visit(&mut self.pages, addr, len, |label, _, _| {
            if !label.writers.contains(&queue) {
                label.writers.push(queue);
            }
        });
    }

    /// Only alone mode assigns a mark. Keep the reset observation immediately
    /// after each dword, in command order, even for repeated values.
    pub(super) fn write(
        &mut self,
        addr: u64,
        data: &[u32],
        due: Option<u64>,
        stamp: WriteStamp,
        mut after: impl FnMut(u64, u32),
    ) {
        let history = &mut self.history;
        Self::visit(&mut self.pages, addr, data.len(), |label, k, a| {
            let value = data[k];
            label.value = Some(value);
            label.fresh = true;
            if due.is_some() {
                label.due = due;
            }
            history.record(
                a,
                &mut label.history_slot,
                LabelEv { kind: b'w', queue: stamp.queue, value, flip: stamp.flip, us: stamp.us },
            );
            after(a, value);
        });
    }

    pub(super) fn history(&self, addr: u64) -> Option<&HistorySlot> {
        let label = self.pages.get(&(addr >> SHIFT))?.get(&offset(addr))?;
        self.history.get(addr, label.history_slot)
    }

    /// Borrow both halves once for all the tests of a wait. The high dword
    /// can have its own page, writers, freshness and delivery mark.
    #[inline]
    pub(super) fn wait(&self, addr: u64, wide: bool) -> Wait<'_> {
        let page = addr >> SHIFT;
        let leaf = self.pages.get(&page);
        let lo = leaf.and_then(|l| l.get(&offset(addr)));
        let hi = if wide {
            let a = addr + 4;
            let other = if a >> SHIFT == page {
                leaf
            } else {
                self.pages.get(&(a >> SHIFT))
            };
            other.and_then(|l| l.get(&offset(a)))
        } else {
            None
        };
        Wait { lo, hi, wide }
    }

    /// At a check, read exactly the writer keys, including pending-only
    /// producers. An unreadable word keeps its old value. All freshness
    /// expires, but producer membership and delivery marks survive.
    pub(super) fn refresh(
        &mut self,
        mut read: impl FnMut(u64) -> Option<u64>,
        mut changed: impl FnMut(u64, u32) -> LabelEv,
    ) -> u64 {
        let mut synced = 0;
        for (&page, leaf) in &mut self.pages {
            for (&off, label) in leaf {
                if !label.writers.is_empty() {
                    let addr = (page << SHIFT) | u64::from(off);
                    if let Some(v) = read(addr) {
                        if label.value != Some(v as u32) {
                            self.history.record(addr, &mut label.history_slot, changed(addr, v as u32));
                        }
                        label.value = Some(v as u32);
                        synced += 1;
                    }
                }
                label.fresh = false;
            }
        }
        synced
    }
}

pub(super) struct Wait<'a> {
    lo: Option<&'a Label>,
    hi: Option<&'a Label>,
    wide: bool,
}

impl<'a> Wait<'a> {
    pub(super) fn value(&self) -> Option<u64> {
        let lo = u64::from(self.lo?.value?);
        if self.wide {
            Some(lo | (u64::from(self.hi?.value?) << 32))
        } else {
            Some(lo)
        }
    }

    pub(super) fn fresh(&self) -> bool {
        self.lo.is_some_and(|l| l.fresh) && (!self.wide || self.hi.is_some_and(|l| l.fresh))
    }

    pub(super) fn cross(&self, queue: u32) -> bool {
        let other = |l: &Label| l.writers.iter().any(|&w| w != queue);
        self.lo.is_some_and(other) || self.hi.is_some_and(other)
    }

    /// Diagnostics report the queues and mark of the addressed dword alone.
    pub(super) fn writers(&self) -> Option<&'a [u32]> {
        let writers = self.lo?.writers.as_slice();
        (!writers.is_empty()).then_some(writers)
    }

    pub(super) fn due(&self) -> Option<u64> {
        self.lo?.due
    }

    /// A mark on either half excludes a mirror read, even after delivery.
    pub(super) fn has_due(&self) -> bool {
        self.due().is_some() || self.hi.is_some_and(|l| l.due.is_some())
    }

    /// For the wait predicate an unmarked half has no outstanding delivery.
    pub(super) fn delivered(&self, done: u64) -> bool {
        done >= self.due().unwrap_or(0) && done >= self.hi.and_then(|l| l.due).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::fx::Set;
    use std::collections::HashMap;

    const STAMP: WriteStamp = WriteStamp { queue: 0, flip: 0, us: 0 };

    #[test]
    fn taking_only_discovers_distinct_producers_in_arrival_order() {
        let mut d = Directory::default();
        d.take(0, 0, 2);
        d.write(0, &[], Some(5), STAMP, |_, _| panic!());
        assert_eq!(d.wait(0, false).writers(), None);
        assert!(d.pages.is_empty());
        assert!(d.history.blocks.is_empty());

        d.take(0, 1, 0);
        assert!(!d.wait(0, false).cross(0));
        assert!(d.wait(0, false).cross(1));
        for q in [0, u32::MAX, 12, 3, 12] {
            d.take(0, 1, q);
        }
        assert!(!d.pages[&0][&0].writers.spilled());
        for q in [8, 0, 8, 9] {
            d.take(0, 1, q);
        }
        let w = d.wait(0, false);
        assert!(d.pages[&0][&0].writers.spilled());
        assert_eq!(w.writers().unwrap(), &[0, u32::MAX, 12, 3, 8, 9]);
        assert!(w.cross(0));
        assert_eq!(w.value(), None);
        assert!(!w.fresh());
        assert!(!w.has_due());
        assert!(w.delivered(0));
    }

    #[test]
    fn wide_waits_keep_half_state_separate_across_pages() {
        for a in [0x1001, 0xffc, 0xfff, 0xffff_fffc, u64::MAX - 7] {
            let mut d = Directory::default();
            d.take(a + 4, 1, 9);
            d.write(a + 4, &[u32::MAX], Some(11), STAMP, |_, _| {});
            let w = d.wait(a, true);
            assert_eq!(w.value(), None);
            assert!(!w.fresh());
            assert!(w.cross(1));
            assert_eq!(w.writers(), None);
            assert_eq!(w.due(), None);
            assert!(w.has_due());
            assert!(!w.delivered(10));
            assert!(!d.wait(a, false).has_due());

            d.take(a, 1, 1);
            d.write(a, &[0], Some(0), STAMP, |_, _| {});
            let low = d.wait(a, false);
            assert_eq!(low.value(), Some(0));
            assert_eq!(low.due(), Some(0));
            assert!(low.has_due() && low.delivered(0));
            assert!(!low.cross(1));
            let w = d.wait(a, true);
            assert_eq!(w.value(), Some(0xffff_ffff_0000_0000));
            assert!(w.fresh() && w.cross(1) && w.cross(9));
            assert!(!w.delivered(10));
            assert!(w.delivered(11));

            d.write(a, &[0], Some(u64::MAX), STAMP, |_, _| {});
            d.take(a, 2, 7);
            let w = d.wait(a, true);
            assert!(w.fresh());
            assert_eq!(w.due(), Some(u64::MAX));
            assert!(!w.delivered(11));
            assert!(w.delivered(u64::MAX));
        }
    }

    #[test]
    fn refresh_reads_only_writer_keys_and_expires_every_fresh_bit() {
        let mut d = Directory::default();
        let a = 0x1_0000_0ffdu64;
        d.take(a, 3, 6);
        d.write(a, &[1, 2], Some(23), STAMP, |_, _| {});
        d.write(a + 12, &[4], None, STAMP, |_, _| {});
        let mut seen = Vec::new();
        let mut changed = Vec::new();
        let count = d.refresh(|x| {
            seen.push(x);
            match x - a {
                0 => Some(0), // Guest reset after delivery.
                4 => None,    // Unreadable: retain the last CP value.
                8 => Some(3), // Taken but never executed.
                _ => panic!("unexpected guest read"),
            }
        }, |x, v| {
            changed.push((x, v));
            LabelEv { kind: b'g', value: v, ..LabelEv::default() }
        });
        changed.sort_unstable();
        assert_eq!(changed, [(a, 0), (a + 8, 3)]);
        seen.sort_unstable();
        assert_eq!(seen, [a, a + 4, a + 8]);
        assert_eq!(count, 2);
        for (i, v) in [0, 2, 3, 4].into_iter().enumerate() {
            let w = d.wait(a + 4 * i as u64, false);
            assert_eq!(w.value(), Some(v));
            assert!(!w.fresh());
            assert_eq!(w.due(), (i < 2).then_some(23));
            assert_eq!(w.cross(7), i < 3);
        }
        d.write(a, &[5], None, STAMP, |_, _| {});
        assert_eq!(d.wait(a, false).due(), Some(23));
        assert!(d.wait(a, false).fresh());
        assert!(!d.wait(a, true).fresh());
        assert_eq!(d.refresh(|_| None, |_, _| panic!("unexpected change")), 0);
        assert_eq!(d.wait(a, false).value(), Some(5));
        assert!(!d.wait(a, false).fresh());
    }

    #[test]
    fn clustered_and_scattered_growth_matches_the_four_tables() {
        let mut d = Directory::default();
        let mut writers = HashMap::<u64, Vec<u32>>::new();
        let mut values = Map::<u64, u32>::default();
        let mut fresh = Set::<u64>::default();
        let mut due = Map::<u64, u64>::default();
        let words: Vec<u32> = (0..2051).collect();
        // Every byte start on two full pages, then one start per distant page.
        // The final run overwrites earlier labels with a smaller mark.
        let runs = (0..4u64)
            .map(|i| (i, words.len(), i as u32, i + 10))
            .chain((1..=2048u64).map(|i| ((i << 32) | (i & 4095), 1, 7, i)))
            .chain([(4095, 1026, 4, 1)]);
        for (addr, len, queue, mark) in runs {
            let data = &words[..len];
            for (k, &v) in data.iter().enumerate() {
                let a = addr + 4 * k as u64;
                let queues = writers.entry(a).or_default();
                if !queues.contains(&queue) {
                    queues.push(queue);
                }
                values.insert(a, v);
                fresh.insert(a);
                due.insert(a, mark);
            }
            d.take(addr, len, queue);
            let mut k = 0;
            d.write(addr, data, Some(mark), STAMP, |a, v| {
                assert_eq!(a, addr + 4 * k as u64);
                assert_eq!(v, data[k]);
                k += 1;
            });
            assert_eq!(k, len);
        }
        assert_eq!(d.pages[&0].len(), 4096);
        assert_eq!(d.pages[&1].len(), 4096);
        assert_eq!(
            d.pages.values().map(Leaf::len).sum::<usize>(),
            writers.len()
        );
        for (&a, queues) in &writers {
            let w = d.wait(a, false);
            assert_eq!(w.writers(), Some(queues.as_slice()));
            assert_eq!(w.value(), values.get(&a).copied().map(u64::from));
            assert_eq!(w.fresh(), fresh.contains(&a));
            assert_eq!(w.due(), due.get(&a).copied());
            let wide = d.wait(a, true);
            let high = a + 4;
            let expected = values
                .get(&high)
                .map(|&h| u64::from(values[&a]) | (u64::from(h) << 32));
            assert_eq!(wide.value(), expected);
            assert_eq!(wide.fresh(), fresh.contains(&a) && fresh.contains(&high));
            let other = |x| writers.get(&x).is_some_and(|qs| qs.iter().any(|&q| q != 3));
            assert_eq!(wide.cross(3), other(a) || other(high));
            let pending = |x| due.get(&x).copied().unwrap_or(0) > 11;
            assert_eq!(wide.delivered(11), !pending(a) && !pending(high));
        }
    }

    #[test]
    fn already_seen_run_reuses_storage_through_the_last_address() {
        let mut d = Directory::default();
        let addr = u64::MAX - 8;
        d.take(addr, 3, 5);
        let page = addr >> SHIFT;
        let capacity = d.pages[&page].capacity();
        for mark in 1..=64 {
            d.take(addr, 3, 5);
            d.write(addr, &[8, 9, 10], Some(mark), STAMP, |_, _| {});
            assert_eq!(d.pages.len(), 1);
            assert_eq!(d.pages[&page].len(), 3);
            assert_eq!(d.pages[&page].capacity(), capacity);
            let w = d.wait(u64::MAX, false);
            assert_eq!(w.writers().unwrap(), &[5]);
            assert_eq!(w.value(), Some(10));
            assert_eq!(w.due(), Some(mark));
        }
    }

    #[test]
    fn history_keeps_packet_metadata_and_the_last_six_events_in_order() {
        let mut d = Directory::default();
        let addr = 0xffc;
        d.take(addr, 2, 3);
        for flip in 0..8 {
            let stamp = WriteStamp { queue: 3, flip, us: 10 * flip };
            d.write(addr, &[flip as u32, 42], None, stamp, |_, _| {});
        }
        d.refresh(|a| Some(if a == addr { 9 } else { 42 }), |a, value| {
            assert_eq!(a, addr);
            LabelEv { kind: b'g', queue: 0, value, flip: 8, us: 81 }
        });
        let events = |a| {
            d.history(a).unwrap().iter()
                .map(|e| (e.kind, e.queue, e.value, e.flip, e.us))
                .collect::<Vec<_>>()
        };
        let mut expected = (3..8).map(|f| (b'w', 3, f as u32, f, 10 * f)).collect::<Vec<_>>();
        expected.push((b'g', 0, 9, 8, 81));
        assert_eq!(events(addr), expected);
        assert_eq!(events(addr + 4), (2..8).map(|f| (b'w', 3, 42, f, 10 * f)).collect::<Vec<_>>());
    }

    #[test]
    fn history_turnover_reuses_blocks_and_rejects_stale_slots() {
        let mut history = History::default();
        let mut first = 0;
        let mut second = 0;
        let mut new = 0;
        let event = LabelEv { value: 1, ..LabelEv::default() };
        history.record(0, &mut first, event);
        history.record(1, &mut second, event);
        let first_block = history.blocks[0].as_ptr();
        for addr in 2..u64::from(HISTORY_LIMIT) {
            let mut slot = 0;
            history.record(addr, &mut slot, event);
        }
        assert_eq!(history.blocks[0].as_ptr(), first_block);
        let blocks = history.blocks.len();
        let latest = LabelEv { value: 2, ..event };
        history.record(0, &mut first, latest);
        assert_eq!(history.used, HISTORY_LIMIT);
        assert_eq!(history.get(0, first).unwrap().iter().count(), 2);
        assert!(history.get(1, second).is_some());

        let new_addr = u64::from(HISTORY_LIMIT);
        history.record(new_addr, &mut new, latest);
        assert_eq!(history.used, 1);
        assert_eq!(history.blocks.len(), blocks);
        assert_eq!(history.blocks[0].as_ptr(), first_block);
        assert_eq!(new, first);
        assert!(history.get(0, first).is_none()); // Slot now belongs to another address.
        assert!(history.get(1, second).is_none()); // Its slot is above the used count.

        history.record(0, &mut first, latest);
        history.record(1, &mut second, latest);
        for (addr, slot) in [(0, first), (1, second), (new_addr, new)] {
            let values = history.get(addr, slot).unwrap().iter().map(|e| e.value).collect::<Vec<_>>();
            assert_eq!(values, [2]);
        }
    }
}
