//! Live indirect arguments whose older refused writer was replaced in queue order.

use super::super::arena::RangeSet;
use crate::gpu::native_frame::submit::MAX_QUEUES;

// On overflow the caller keeps using the original conservative book.
const MAX_SPANS_PER_QUEUE: usize = 1 << 14;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct QueueCoverage {
    // Keep refused coverage from other queues even after they record a replacement.
    // Publication order is insufficient to order their work with an indirect read.
    refused: RangeSet,
    replaced: RangeSet,
    mapping: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct OrderedArgs {
    queues: [QueueCoverage; MAX_QUEUES],
    incomplete: bool,
}

impl OrderedArgs {
    pub(super) fn note(&mut self, slot: usize, start: u64, end: u64) {
        if self.incomplete || start >= end {
            return;
        }
        let Some(queue) = self.queues.get_mut(slot) else {
            self.disable();
            return;
        };
        queue.refused.add(start, end);
        if queue.replaced.overlaps(start, end) {
            queue.replaced.remove(start, end);
        }
        self.check_size(slot);
    }

    pub(super) fn forget_replacements(&mut self) {
        for queue in &mut self.queues {
            queue.replaced = RangeSet::default();
        }
    }

    pub(super) fn replace(&mut self, slot: usize, start: u64, end: u64, mapping: u64) {
        let Some(queue) = self.queues.get_mut(slot) else { return };
        if self.incomplete || !queue.refused.overlaps(start, end) {
            return;
        }
        if queue.mapping != mapping {
            queue.replaced = RangeSet::default();
            queue.mapping = mapping;
        }
        queue.replaced.add(start, end);
        self.check_size(slot);
    }

    pub(super) fn proves(&self, slot: usize, start: u64, end: u64, mapping: u64) -> bool {
        let Some(queue) = self.queues.get(slot) else { return false };
        if self.incomplete || queue.mapping != mapping || !queue.replaced.overlaps(start, end) {
            return false;
        }
        // Only the bytes a refusal may have written need a replacement. Other bytes
        // still go through the normal mapping, residency and argument checks.
        let parts = queue.refused.pieces(start, end);
        !parts.is_empty()
            && parts.iter().all(|&(lo, hi)| queue.replaced.covers(lo, hi))
            && self.queues.iter().enumerate().all(|(other, coverage)| {
                other == slot || !coverage.refused.overlaps(start, end)
            })
    }

    fn check_size(&mut self, slot: usize) {
        let queue = &self.queues[slot];
        if queue.refused.len() + queue.replaced.len() > MAX_SPANS_PER_QUEUE {
            self.disable();
        }
    }

    fn disable(&mut self) {
        self.queues = Default::default();
        self.incomplete = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_args_checks_all_refused_bytes_and_the_mapping() {
        let mut args = OrderedArgs::default();
        args.note(0, 4, 12);
        args.replace(0, 0, 8, 1);
        assert!(!args.proves(0, 0, 12, 1));
        args.replace(0, 8, 12, 1);
        assert!(args.proves(0, 0, 12, 1));
        assert!(!args.proves(1, 0, 12, 1));
        assert!(!args.proves(0, 0, 12, 2));
        args.replace(0, 8, 12, 2);
        assert!(!args.proves(0, 0, 12, 2));
        args.replace(0, 4, 8, 2);
        assert!(args.proves(0, 0, 12, 2));
        args.note(0, 7, 9);
        assert!(!args.proves(0, 0, 12, 2));
        args.replace(0, 4, 12, 2);
        args.note(1, 11, 12);
        assert!(!args.proves(0, 0, 12, 2));
        args.replace(1, 4, 12, 2);
        assert!(!args.proves(1, 0, 12, 2));
    }
}
