use super::{code, current, emit, lower::Origin, now, timing, words, Tag, U};

#[derive(Clone, Copy)]
struct Consumer {
    parent: u64,
    queue: u64,
    kind: u64,
}

impl Consumer {
    fn current() -> Option<Self> {
        let parent = current();
        let origin = Origin::current()?;
        (parent != 0).then(|| Self { parent, queue: origin.queue(), kind: timing::kind() })
    }

    fn ranges(self, ranges: &[(u64, u64)], sequence: u64, reason: u64, path: u64, elapsed: Option<(u64, u64)>) {
        let _excluded = timing::exclude();
        let producer = if matches!(reason, code::sync::SAME_QUEUE | code::sync::SLOT | code::sync::OPEN_BATCH) { self.queue } else { U };
        let (first, rest) = ranges.split_first().map_or(((U, U), &[][..]), |(first, rest)| (*first, rest));
        let row = emit(Tag::Sync, self.parent, [producer, sequence, self.queue, self.kind, first.0, first.1, U, reason]);
        if row == 0 {
            return;
        }
        words(row, code::words::SYNC_PATH, &[path, if elapsed.is_some() { 2 } else { 0 }]);
        for &(base, bytes) in rest {
            emit(Tag::Sync, self.parent, [producer, sequence, self.queue, self.kind, base, bytes, U, reason]);
        }
        if let Some((ticks, result)) = elapsed {
            let range = if rest.is_empty() { first } else { (U, U) };
            emit(Tag::Wait, row, [reason, producer, sequence, self.kind, range.0, range.1, ticks, result]);
        }
    }
}

pub(in crate::gpu) fn path(ranges: &[(u64, u64)], sequence: u64, reason: u64, path: u64) {
    if let Some(consumer) = Consumer::current() {
        consumer.ranges(ranges, sequence, reason, path, None);
    }
}

pub(in crate::gpu) struct WaitClock {
    consumer: Consumer,
    first: u64,
}

impl WaitClock {
    pub(in crate::gpu) fn start() -> Option<Self> {
        if !super::history(super::group::LOWER) {
            return None;
        }
        Consumer::current().map(|consumer| Self { consumer, first: now() })
    }

    pub(in crate::gpu) fn finish(self, ranges: &[(u64, u64)], sequence: u64, reason: u64, path: u64, result: u64) {
        let end = now();
        let ticks = if self.first == 0 || end == 0 { U } else { end.checked_sub(self.first).unwrap_or(U) };
        self.consumer.ranges(ranges, sequence, reason, path, Some((ticks, result)));
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) struct Publication {
    parent: u64,
    queue: u64,
}

impl Publication {
    pub(in crate::gpu) fn capture() -> Option<Self> {
        if !super::history(super::group::LOWER) { return None; }
        let parent = current();
        if parent == 0 { return None; }
        Some(Self { parent, queue: Origin::current()?.queue() })
    }

    pub(in crate::gpu) fn completed(self, base: u64, bytes: u64, packet: u64, opcode: u32) {
        let _excluded = timing::exclude();
        let after = crate::gpu::cp::after_batch();
        let row = emit(Tag::Sync, self.parent, [self.queue, after, U, code::kind::SIDE_EFFECT, base, bytes, U, code::sync::PUBLISH]);
        if row != 0 {
            words(row, code::words::SITE, &[packet, opcode.into()]);
        }
    }
}
