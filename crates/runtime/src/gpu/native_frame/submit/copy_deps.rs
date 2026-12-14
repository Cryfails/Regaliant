//! Opt-in submission receipt for a selected live copy probe read. Never supplies a dependency to the engine.

use super::super::compute::{At, GuestRange};
use super::super::issue::seam::Use;
use super::super::resource::{Backing, Content, Coverage, Operation, Producer, Resource, ResourceVersion, Store, WriteDeclaration, checked_end};
use super::{MAX_QUEUES, Side, SubmitItem, WaitValues};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, OnceLock};

pub(super) const COPY_UNPROVEN: &str = "descriptor_copy_unproven";

/// The resource history supplies the pinned current version and its real
/// receipt. Only byte coverage from that copy can order a descriptor read.
/// Mapping, alias and blocker checks remain with the caller's visibility gate.
pub(super) fn descriptor_producer(
    version: &ResourceVersion,
    bytes: GuestRange,
) -> Result<Operation, super::Stop> {
    let Producer::Gpu { write, .. } = &version.producer else {
        return Err(super::Stop(COPY_UNPROVEN));
    };
    check_copy_piece(version, write.declaration(), write.store(), write.backing(), bytes)
}

fn check_copy_piece(
    version: &ResourceVersion,
    declaration: &WriteDeclaration,
    store: &Store,
    backing: Backing,
    bytes: GuestRange,
) -> Result<Operation, super::Stop> {
    let covers = |range: GuestRange| {
        range.base <= bytes.base && checked_end(bytes).ok().zip(checked_end(range).ok()).is_some_and(|(read, end)| read <= end)
    };
    let copied = match store.overwrite {
        Coverage::Whole => store.region.bytes,
        Coverage::Bytes(range) => range,
        _ => return Err(super::Stop(COPY_UNPROVEN)),
    };
    if !matches!(declaration.usage, Use::TransferDst | Use::Write)
        || !matches!(version.region.resource, Resource::Buffer(_) | Resource::Metadata(_))
        || store.origin.is_none() || version.origin != store.origin
        || declaration.reach.resource != store.region.resource || store.region.resource != version.region.resource
        || store.content != Content::Plain || version.content != Content::Plain
        || !covers(declaration.reach.bytes) || !covers(version.region.bytes) || !covers(store.region.bytes) || !covers(copied)
        || version.backing.clip(bytes).ok().zip(backing.clip(bytes).ok()).is_none_or(|(current, recorded)| current != recorded)
    {
        return Err(super::Stop(COPY_UNPROVEN));
    }
    Ok(declaration.op)
}

const CAPACITY: usize = 1024;
const READS_PER_PACKET: u8 = 3;

#[derive(Clone, Copy)]
struct Selected {
    queue: u32,
    submit: u64,
    first: u64,
    second: Option<u64>,
}

impl Selected {
    fn parse(value: &str) -> Option<Self> {
        let (queue, rest) = value.split_once(':')?;
        let (submit, packets) = rest.split_once(':')?;
        let (first, second) = packets
            .split_once(',')
            .map_or((packets, None), |(a, b)| (a, Some(b)));
        let queue = queue.parse().ok()?;
        let submit = submit.parse().ok()?;
        let first = first.parse().ok()?;
        let second = match second {
            Some(v) => Some(v.parse().ok()?),
            None => None,
        };
        (first != 0 && second.is_none_or(|v| v != 0 && v != first)).then_some(Self {
            queue,
            submit,
            first,
            second,
        })
    }

    fn index(self, at: At) -> Option<usize> {
        if at.queue != self.queue || at.submit != self.submit {
            return None;
        }
        if at.seq == self.first {
            Some(0)
        } else if Some(at.seq) == self.second {
            Some(1)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct QueueId {
    pub family: Option<u32>,
    pub handle: u64,
}

#[derive(Clone, Copy, Debug)]
// Some fields are exclusively for the raw diagnostic log.
#[allow(dead_code)]
pub(super) enum Event {
    OpenCmd {
        slot: usize,
        value: u64,
        cmd: u64,
        begin_hook: bool,
    },
    Close {
        slot: usize,
        item: SubmitItem,
    },
    Wait {
        slot: usize,
        value: u64,
        writer: usize,
        wait: u64,
        reason: &'static str,
    },
    LocalBarrier {
        slot: usize,
        value: u64,
        cmd: u64,
        wait: u64,
        effect: usize,
        at_begin_hook: bool,
    },
    QueueSide {
        slot: usize,
        side: Side,
    },
    BindTarget {
        slot: usize,
        value: u64,
        after_game: u64,
        after_side: u64,
    },
    QueueStopped {
        slot: usize,
    },
    Game {
        queue: QueueId,
        slot: usize,
        item: SubmitItem,
        item_count: usize,
        item_index: usize,
    },
    Side {
        queue: QueueId,
        slot: usize,
        side: Side,
    },
    Bind {
        queue: QueueId,
        value: u64,
        waits: WaitValues,
        side_waits: WaitValues,
    },
    Failed,
}

/// Only the real Vulkan backend provides a history, and only when a probe selector is set.
pub struct CopyDependencyHistory {
    selected: Selected,
    queues: [QueueId; MAX_QUEUES],
    entries: Box<[OnceLock<Event>]>,
    reserved: AtomicUsize,
    published: AtomicUsize,
    overflow: AtomicBool,
    sampled: [AtomicU8; 2],
    logged: AtomicUsize,
}

impl CopyDependencyHistory {
    pub(super) fn from_env(queues: impl FnOnce() -> [QueueId; MAX_QUEUES]) -> Option<Arc<Self>> {
        let address = std::env::var("DS_LIVE_COPY_PROBE").ok()?;
        let address = u64::from_str_radix(address.trim().trim_start_matches("0x"), 16).ok()?;
        if address == 0 || address & 3 != 0 || address.checked_add(4).is_none() {
            return None;
        }
        let raw = std::env::var("DS_LIVE_COPY_DEPS").ok()?;
        let Some(selected) = Selected::parse(raw.trim()) else {
            crate::warn!(
                "LIVE COPY DEPS invalid selector, expected queue:submission:packet[,packet]"
            );
            return None;
        };
        Some(Arc::new(Self::new(selected, queues(), CAPACITY)))
    }

    fn new(selected: Selected, queues: [QueueId; MAX_QUEUES], capacity: usize) -> Self {
        Self {
            selected,
            queues,
            entries: (0..capacity).map(|_| OnceLock::new()).collect(),
            reserved: AtomicUsize::new(0),
            published: AtomicUsize::new(0),
            overflow: AtomicBool::new(false),
            sampled: std::array::from_fn(|_| AtomicU8::new(0)),
            logged: AtomicUsize::new(0),
        }
    }

    /// Reserve before changing a dependency tuple or calling Vulkan. Reservation is never evidence of a successful submit.
    pub(super) fn reserve(&self, count: usize) -> Option<Reservation<'_>> {
        if count == 0 || self.overflow.load(SeqCst) {
            return None;
        }
        let first = self.reserved.fetch_add(count, SeqCst);
        let end = first.saturating_add(count);
        if end > self.entries.len() {
            self.overflow.store(true, SeqCst);
            return None;
        }
        Some(Reservation {
            history: self,
            first,
            end,
        })
    }

    fn publish(&self) {
        loop {
            let previous = self.published.load(SeqCst);
            let ready = self.entries[previous..]
                .iter()
                .take_while(|entry| entry.get().is_some())
                .count();
            if ready == 0
                || self
                    .published
                    .compare_exchange(previous, previous + ready, SeqCst, SeqCst)
                    .is_ok()
            {
                return;
            }
        }
    }

    fn boundary(&self) -> Boundary {
        let first = self.reserved.load(SeqCst);
        let published = self.published.load(SeqCst);
        let last = self.reserved.load(SeqCst);
        let issue = if last > self.entries.len() || self.overflow.load(SeqCst) {
            Some("overflow")
        } else if first != last || published != last {
            Some("in_flight")
        } else {
            None
        };
        Boundary {
            prefix: published.min(first),
            reserved: last,
            issue,
        }
    }

    pub(super) fn capture(
        &self,
        at: At,
        slot: usize,
        range: GuestRange,
        spine: &super::Spine,
    ) -> Option<Cut> {
        let index = self.selected.index(at)?;
        let read = self.sampled[index]
            .fetch_update(SeqCst, SeqCst, |n| (n < READS_PER_PACKET).then_some(n + 1))
            .ok()?
            + 1;
        let read_counters = || -> (WaitValues, WaitValues) {
            (
                std::array::from_fn(|i| spine.submitted_through(i)),
                std::array::from_fn(|i| spine.done_value(i)),
            )
        };
        let (submitted, done) = read_counters();
        let mut boundary = self.boundary();
        if spine.fatal().is_some() || spine.host.shutting_down() {
            boundary.issue = Some("stopped");
        } else if (submitted, done) != read_counters() {
            boundary.issue = Some("timeline_changed");
        }
        Some(Cut {
            at,
            slot,
            range,
            read,
            submitted,
            done,
            waited: std::array::from_fn(|i| spine.waited_a[slot][i].load(SeqCst)),
            boundary,
        })
    }

    pub(super) fn log(&self, mut cut: Cut, mem: u64, map: u64, spine: &super::Spine) {
        // The query reads done while pruning, then done and waited for coverage.
        // A later submission or publication must not be attributed to the earlier query.
        if cut.boundary.issue.is_none() {
            if self.boundary() != cut.boundary {
                cut.boundary.issue = Some("journal_changed");
            } else if (0..MAX_QUEUES).any(|i| {
                spine.submitted_through(i) != cut.submitted[i]
                    || spine.done_value(i) != cut.done[i]
                    || spine.waited_a[cut.slot][i].load(SeqCst) != cut.waited[i]
            }) {
                cut.boundary.issue = Some("timeline_changed");
            } else if spine.fatal().is_some() || spine.host.shutting_down() {
                cut.boundary.issue = Some("stopped");
            }
        }
        let Cut {
            at,
            slot,
            range,
            read,
            submitted,
            done,
            waited,
            boundary,
        } = cut;
        let Boundary {
            prefix,
            reserved,
            issue,
        } = boundary;
        let mut native = Native::default();
        let mut reader = Reader::new();
        let entries = &self.entries[..prefix];
        let result = entries.iter().try_for_each(|entry| {
            let event = *entry.get().ok_or("missing_record")?;
            native.apply(event)?;
            reader.apply(slot, event)
        });
        let first = self.logged.load(SeqCst);
        for (id, entry) in entries.iter().enumerate().skip(first) {
            crate::info!("LIVE COPY DEPS event={} {:?}", id + 1, entry.get());
        }
        self.logged.fetch_max(prefix, SeqCst);
        let inconsistent = (!Native::waits(&native.game, &submitted)
            || !Native::waits(&submitted, &done)).then_some("unmatched_counter");
        let status = issue.or(result.err()).or(inconsistent).unwrap_or("recorded");
        let queue = self.queues[slot];
        crate::info!(
            "LIVE COPY DEPS cut q{} #{} sub={} pc={:#x} slot={slot} read={read} range={:#x}+{:#x} mem={mem:x} map={map:x} status={status} prefix={prefix} reserved={reserved} queue={queue:?} submitted={submitted:?} done={done:?} waited={waited:?} native={native:?} reader={reader:?}",
            at.queue,
            at.seq,
            at.submit,
            at.packet,
            range.base,
            range.len
        );
    }
}

pub struct Cut {
    at: At,
    slot: usize,
    range: GuestRange,
    read: u8,
    submitted: WaitValues,
    done: WaitValues,
    waited: WaitValues,
    boundary: Boundary,
}

#[derive(Debug, PartialEq, Eq)]
struct Boundary {
    prefix: usize,
    reserved: usize,
    issue: Option<&'static str>,
}

pub(super) struct Reservation<'a> {
    history: &'a CopyDependencyHistory,
    first: usize,
    end: usize,
}

impl Reservation<'_> {
    pub(super) fn finish(self, event: Event) {
        self.finish_batch(|_| event);
    }

    pub(super) fn finish_batch(self, event: impl Fn(usize) -> Event) {
        for (i, entry) in self.history.entries[self.first..self.end]
            .iter()
            .enumerate()
        {
            // Reservation indices are exclusive. Setting a cell cannot wait on another writer.
            let _ = entry.set(event(i));
        }
        self.history.publish();
    }
}

/// Validate native timeline references. Queue order and a prior value by themselves do not prove memory coverage.
#[derive(Debug, Default)]
struct Native {
    game: WaitValues,
    side: WaitValues,
    bind: u64,
}

impl Native {
    fn waits(current: &WaitValues, waits: &WaitValues) -> bool {
        current
            .iter()
            .zip(waits)
            .all(|(&known, &need)| known >= need)
    }

    fn apply(&mut self, event: Event) -> Result<(), &'static str> {
        match event {
            Event::Game {
                queue,
                slot,
                item,
                item_count,
                item_index,
            } => {
                if queue.handle == 0
                    || item_index >= item_count
                    || item.value != self.game[slot] + 1
                    || !Self::waits(&self.game, &item.waits)
                    || item.bind_wait.is_some_and(|v| v > self.bind)
                    || item.side_wait.is_some_and(|v| v > self.side[slot])
                {
                    return Err("missing_game_predecessor");
                }
                self.game[slot] = item.value;
            }
            Event::Side { queue, slot, side } => {
                if queue.handle == 0
                    || side.value != self.side[slot] + 1
                    || side.after > self.game[slot]
                    || !Self::waits(&self.game, &side.waits)
                    || side.bind_wait.is_some_and(|v| v > self.bind)
                {
                    return Err("missing_side_predecessor");
                }
                self.side[slot] = side.value;
            }
            Event::Bind {
                queue,
                value,
                waits,
                side_waits,
            } => {
                if queue.handle == 0
                    || queue.family.is_none()
                    || value != self.bind + 1
                    || !Self::waits(&self.game, &waits)
                    || !Self::waits(&self.side, &side_waits)
                {
                    return Err("missing_bind_predecessor");
                }
                self.bind = value;
            }
            Event::Failed => return Err("failed_native_call"),
            Event::QueueStopped { .. } => return Err("queue_stopped"),
            _ => {}
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Reader {
    open: SubmitItem,
    begin_hook: bool,
}

impl Reader {
    fn new() -> Self {
        Self {
            open: SubmitItem {
                value: 1,
                cmd: None,
                waits: [0; MAX_QUEUES],
                bind_wait: None,
                side_wait: None,
            },
            begin_hook: false,
        }
    }

    fn apply(&mut self, reader: usize, event: Event) -> Result<(), &'static str> {
        match event {
            Event::Close { slot, item } if slot == reader => {
                if self.open.value != item.value
                    || self.open.cmd != item.cmd
                    || self.open.waits != item.waits
                    || self.open.bind_wait != item.bind_wait
                    || self.open.side_wait != item.side_wait
                {
                    return Err("missing_open_record");
                }
                *self = Self::new();
                self.open.value = item.value + 1;
            }
            Event::OpenCmd {
                slot,
                value,
                cmd,
                begin_hook,
            } if slot == reader => {
                if self.open.value != value || self.open.cmd.is_some() {
                    return Err("missing_open_record");
                }
                self.open.cmd = Some(cmd);
                self.begin_hook = begin_hook;
            }
            Event::Wait {
                slot,
                value,
                writer,
                wait,
                ..
            } if slot == reader => {
                if self.open.value != value {
                    return Err("missing_open_record");
                }
                self.open.waits[writer] = wait;
            }
            Event::QueueSide { slot, side } if slot == reader => {
                self.open.side_wait = Some(side.value)
            }
            Event::BindTarget { slot, value, .. } if slot == reader => {
                self.open.bind_wait = Some(value)
            }
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_deps_descriptor_piece_requires_full_byte_coverage_and_current_backing() {
        use crate::gpu::native_frame::{
            issue::seam::{BufRef, RangeMark},
            resource::{Batch, Region, Storage, Timeline, VersionId},
        };
        use ash::vk::{self, Handle};

        let bytes = GuestRange { base: 0x1000, len: 720 };
        let region = Region {
            resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1), offset: 0, len: bytes.len }),
            bytes, rect: None, z: None, samples: None,
        };
        let backing = Backing {
            allocation: 1,
            storage: Storage::Owned { bytes, offset: 0, lifetime: 1 },
            mark: RangeMark { touched: 0, image: 0, cp: 0, map: 0, copies: 0 },
            watch: 0,
        };
        let version = ResourceVersion {
            id: VersionId(2), region, backing, producer: Producer::Host { event: 1 },
            content: Content::Plain, origin: Some(VersionId(1)),
        };
        let op = Operation {
            at: At { queue: crate::gpu::GFX, submit: 1, seq: 14, packet: 0 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 },
            recording: 1,
            ordinal: 0,
        };
        let declaration = WriteDeclaration { op, output: 0, usage: Use::Write, reach: region, load: Coverage::None, overwrite: Coverage::Whole };
        let store = Store { region, overwrite: Coverage::Bytes(bytes), content: Content::Plain, origin: version.origin };
        assert_eq!(check_copy_piece(&version, &declaration, &store, backing, bytes), Ok(op));
        let short = Store { overwrite: Coverage::Bytes(GuestRange { len: 716, ..bytes }), ..store };
        assert_eq!(check_copy_piece(&version, &declaration, &short, backing, bytes), Err(super::super::Stop(COPY_UNPROVEN)));
        let remapped = Backing { allocation: 2, ..backing };
        assert_eq!(check_copy_piece(&version, &declaration, &store, remapped, bytes), Err(super::super::Stop(COPY_UNPROVEN)));
        assert_eq!(descriptor_producer(&version, bytes), Err(super::super::Stop(COPY_UNPROVEN)));
    }

    const QUEUE: QueueId = QueueId {
        family: Some(0),
        handle: 1,
    };

    fn game(
        slot: usize,
        value: u64,
        waits: WaitValues,
        bind_wait: Option<u64>,
        side_wait: Option<u64>,
    ) -> Event {
        Event::Game {
            queue: QUEUE,
            slot,
            item: SubmitItem {
                value,
                cmd: Some(7),
                waits,
                bind_wait,
                side_wait,
            },
            item_count: 1,
            item_index: 0,
        }
    }

    #[test]
    fn copy_deps_selector_and_exact_command() {
        let selected = Selected::parse("56:1:16,512").unwrap();
        let at = At {
            queue: 56,
            submit: 1,
            seq: 512,
            packet: 0x102ec9234c,
        };
        assert_eq!(selected.index(at), Some(1));
        assert_eq!(selected.index(At { seq: 16, ..at }), Some(0));
        assert_eq!(selected.index(At { submit: 2, ..at }), None);
        assert_eq!(selected.index(At { queue: 55, ..at }), None);
        assert!(Selected::parse("56:1:16,16").is_none());
        assert!(Selected::parse("56:1:16,512,513").is_none());
    }

    #[test]
    fn copy_deps_cut_rejects_pending_records_and_overflow() {
        let journal = CopyDependencyHistory::new(
            Selected::parse("56:1:512").unwrap(),
            [QUEUE; MAX_QUEUES],
            3,
        );
        assert_eq!(
            journal.boundary(),
            Boundary {
                prefix: 0,
                reserved: 0,
                issue: None
            }
        );
        let first = journal.reserve(1).unwrap();
        journal
            .reserve(2)
            .unwrap()
            .finish_batch(|idx| game(4, idx as u64 + 1, [0; MAX_QUEUES], None, None));
        assert_eq!(
            journal.boundary(),
            Boundary {
                prefix: 0,
                reserved: 3,
                issue: Some("in_flight")
            }
        );
        first.finish(game(0, 1, [0; MAX_QUEUES], None, None));
        let cut = journal.boundary();
        assert_eq!(
            cut,
            Boundary {
                prefix: 3,
                reserved: 3,
                issue: None
            }
        );
        assert!(journal.reserve(1).is_none());
        assert_eq!(
            journal.boundary(),
            Boundary {
                prefix: 3,
                reserved: 4,
                issue: Some("overflow")
            }
        );
        assert_eq!(cut.issue, None);
    }

    #[test]
    fn copy_deps_native_edges_require_earlier_successful_calls() {
        let mut native = Native::default();
        let waits = [1, 0, 0, 0, 0, 0, 0, 0];
        let none = [0; MAX_QUEUES];
        let producer = game(0, 1, none, None, None);
        let Event::Game { item, .. } = producer else {
            unreachable!()
        };
        native.apply(Event::Close { slot: 0, item }).unwrap();
        assert_eq!(
            native.apply(game(4, 1, waits, None, None)),
            Err("missing_game_predecessor")
        );
        native.apply(producer).unwrap();
        native.apply(game(4, 1, waits, None, None)).unwrap();
        let side = Side {
            cmd: 7,
            pool: 0,
            value: 1,
            after: 1,
            waits: none,
            bind_wait: Some(1),
        };
        assert_eq!(
            native.apply(Event::Side {
                queue: QUEUE,
                slot: 4,
                side
            }),
            Err("missing_side_predecessor")
        );
        native
            .apply(Event::Bind {
                queue: QUEUE,
                value: 1,
                waits,
                side_waits: none,
            })
            .unwrap();
        native
            .apply(Event::Side {
                queue: QUEUE,
                slot: 4,
                side,
            })
            .unwrap();
        native.apply(game(4, 2, none, Some(1), Some(1))).unwrap();
        assert_eq!(
            native.apply(game(4, 4, none, None, None)),
            Err("missing_game_predecessor")
        );
        assert_eq!(native.apply(Event::Failed), Err("failed_native_call"));
    }
}
