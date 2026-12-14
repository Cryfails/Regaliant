//! Bounded host evidence for a lost Vulkan device. None of this data is used
//! to record, submit, wait for, or retire game work.

use super::{CmdId, MAX_QUEUES, WaitValues};
use super::binds::{BlockBind, OpaqueBind};
use crate::gpu::native_frame::{compute::At, resource::{Batch, Operation, Timeline}};
use ash::vk;
use parking_lot::{Mutex, MutexGuard};
use std::{collections::VecDeque, mem::size_of, sync::{OnceLock, atomic::{AtomicBool, AtomicU64, Ordering}}, time::{Duration, Instant}};

const TIMELINES: usize = 2 * MAX_QUEUES + 1;
const GAME: (usize, usize) = (1024, 1024);
const SIDE: (usize, usize) = (192, 192);
const BIND: (usize, usize) = (256, 128);
const OPERANDS: usize = 4;
const FAULT_MATCH_CAP: usize = 16;

fn index(timeline: Timeline) -> usize {
    match timeline {
        Timeline::Queue(slot) => slot,
        Timeline::GraphicsSide(slot) => MAX_QUEUES + slot,
        Timeline::SparseBind => TIMELINES - 1,
    }
}

fn timeline(index: usize) -> Timeline {
    match index {
        0..MAX_QUEUES => Timeline::Queue(index),
        i if i < 2 * MAX_QUEUES => Timeline::GraphicsSide(i - MAX_QUEUES),
        _ => Timeline::SparseBind,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Occurrence {
    pub batch: Batch,
    pub at: Option<At>,
    /// The recorder's state generation. The batch value identifies the
    /// native command-buffer recording even when a pooled handle is reused.
    pub recording: Option<u64>,
}

impl From<Operation> for Occurrence {
    fn from(op: Operation) -> Self {
        Self { batch: op.batch, at: Some(op.at), recording: Some(op.recording) }
    }
}

impl From<Batch> for Occurrence {
    fn from(batch: Batch) -> Self {
        Self { batch, at: None, recording: None }
    }
}

// The owners of the actual vkCmd* calls supply these fields. None means the
// caller could not observe that value on the host. In particular a descriptor
// range is a binding, not the address a GPU instruction eventually computes.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operand {
    Buffer {
        handle: u64,
        generation: Option<u64>,
        /// The native buffer's base device address, before adding offset.
        address: Option<u64>,
        offset: u64,
        bytes: u64,
        write: bool,
    },
    Image {
        image: u64,
        view: Option<u64>,
        generation: Option<u64>,
        aspects: u32,
        mips: [u32; 2],
        layers: [u32; 2],
        write: bool,
    },
    SparseBlock { image: u64, bind: BlockBind },
    SparseOpaque { image: u64, bind: OpaqueBind },
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Work {
    Direct { start: [u32; 3], groups: [u32; 3] },
    DispatchIndirect { buffer: u64, offset: u64 },
    Draw { count: u32, instances: u32 },
    DrawIndirect { buffer: u64, offset: u64, count: u32, stride: u32, count_source: Option<(u64, u64)> },
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Command {
    pub kind: &'static str,
    pub pipeline: Option<u64>,
    pub shaders: [Option<u64>; 2],
    pub store: [Option<u64>; 2],
    pub descriptors: Option<Operand>,
    pub work: Option<Work>,
}

impl Command {
    pub(crate) fn named(kind: &'static str) -> Self {
        Self { kind, pipeline: None, shaders: [None; 2], store: [None; 2], descriptors: None, work: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Emitted {
    timeline: Timeline,
    serial: u64,
}

#[derive(Debug)]
struct Row {
    at: Occurrence,
    ordinal: u64,
    cmd: CmdId,
    command: Command,
    publication: Option<Result<(), &'static str>>,
    operands: [Option<Operand>; OPERANDS],
    omitted_operands: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Edges {
    pub game: WaitValues,
    pub side: WaitValues,
    pub bind: Option<u64>,
    pub side_after: Option<(usize, u64)>,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(super) struct PhysicalQueue {
    pub family: Option<u32>,
    pub raw: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Submit {
    #[default]
    Open,
    Closed,
    InCall,
    Returned(vk::Result),
}

#[derive(Clone, Copy, Debug, Default)]
struct Boundary {
    value: u64,
    cmd: Option<CmdId>,
    edges: Edges,
    queue: Option<PhysicalQueue>,
    ended: Option<vk::Result>,
    submit: Submit,
    emissions: u64,
    attempted_at: Option<Duration>,
    returned_at: Option<Duration>,
}

const fn payload_bytes((batches, rows): (usize, usize)) -> usize {
    batches * size_of::<Boundary>() + rows * size_of::<Row>()
}

const _: () = {
    assert!(payload_bytes(GAME) <= 1024 * 1024);
    assert!(payload_bytes(SIDE) <= 256 * 1024);
    assert!(payload_bytes(BIND) <= 256 * 1024);
};

#[derive(Clone, Copy, Default)]
struct Progress {
    reached: u64,
    at: Option<Duration>,
    accepted: u64,
    published: u64,
}

#[derive(Default)]
struct Omitted {
    first: u64,
    last: u64,
    count: u64,
}

impl Omitted {
    fn add(&mut self, value: u64) {
        if self.count == 0 {
            self.first = value;
        } else {
            self.first = self.first.min(value);
        }
        self.last = self.last.max(value);
        self.count += 1;
    }
}

struct Lane {
    boundaries: Box<[Boundary]>,
    rows: VecDeque<Row>,
    row_capacity: usize,
    first_serial: u64,
    progress: Progress,
    evicted_unreached: Omitted,
    recording: Option<(CmdId, u64)>,
}

impl Lane {
    fn new((batches, emissions): (usize, usize)) -> Self {
        Self {
            boundaries: vec![Boundary::default(); batches].into_boxed_slice(),
            rows: VecDeque::with_capacity(emissions),
            row_capacity: emissions,
            first_serial: 0,
            progress: Progress::default(),
            evicted_unreached: Omitted::default(),
            recording: None,
        }
    }

    fn boundary(&mut self, value: u64) -> Option<&mut Boundary> {
        let slot = (value % self.boundaries.len() as u64) as usize;
        let boundary = &mut self.boundaries[slot];
        if value == 0 || value < boundary.value {
            return None;
        }
        if value != boundary.value {
            if boundary.value > self.progress.reached {
                self.evicted_unreached.add(boundary.value);
            }
            *boundary = Boundary { value, ..Boundary::default() };
        }
        Some(boundary)
    }

    fn emit(&mut self, at: Occurrence, cmd: CmdId, command: Command, mut operands: impl Iterator<Item = Operand>, operand_count: usize) -> Option<Emitted> {
        let boundary = self.boundary(at.batch.value)?;
        boundary.cmd = (cmd != 0).then_some(cmd);
        let ordinal = boundary.emissions;
        boundary.emissions += 1;
        if self.rows.len() == self.row_capacity {
            // Prefer recycling observed GPU completions. When every entry is
            // still live, keep the earlier candidates and count the omission.
            if self.rows.front()?.at.batch.value > self.progress.reached {
                return None;
            }
            self.rows.pop_front();
            self.first_serial += 1;
        }
        let serial = self.first_serial + self.rows.len() as u64;
        self.rows.push_back(Row {
            at, ordinal, cmd, command, publication: None,
            operands: std::array::from_fn(|_| operands.next()),
            omitted_operands: operand_count.saturating_sub(OPERANDS),
        });
        Some(Emitted { timeline: at.batch.timeline, serial })
    }
}

pub(super) struct LossRecord {
    frozen: AtomicBool,
    started: Instant,
    lanes: [Mutex<Lane>; TIMELINES],
    // One recording per live timeline. The handle is a lookup hint only.
    // The batch identity is read under the same lock as the append.
    active: [AtomicU64; TIMELINES - 1],
}

static RECORD: OnceLock<LossRecord> = OnceLock::new();

pub(super) fn init() -> &'static LossRecord {
    RECORD.get_or_init(|| LossRecord::new(GAME, SIDE, BIND))
}

/// Call immediately after the actual vkCmd* that recorded the operation.
/// A missing token means the capture was unavailable or full.
#[allow(dead_code)] // draw, dispatch and image emission sites are owned by other lanes
pub(crate) fn emitted(at: impl Into<Occurrence>, cmd: CmdId, command: Command, operands: &[Operand]) -> Option<Emitted> {
    RECORD.get()?.emit(at.into(), cmd, command, operands.iter().copied(), operands.len())
}

/// For helpers that have the actual command buffer and no resource operation.
/// The live batch's timeline and value also distinguish pooled recordings.
#[allow(dead_code)] // the native helper owners supply the actual emissions
pub(crate) fn emitted_on_cmd(cmd: CmdId, at: Option<At>, command: Command, operands: &[Operand]) -> Option<Emitted> {
    RECORD.get()?.emit_on_cmd(cmd, at, command, operands)
}

/// Feed the post-emission write-publication result back to the same row.
#[allow(dead_code)] // the draw and compute owners supply the publication result
pub(crate) fn published(token: Option<Emitted>, result: Result<(), &'static str>) {
    if let (Some(record), Some(token)) = (RECORD.get(), token) {
        record.publish(token, result);
    }
}

pub(in crate::gpu::native_frame) fn freeze() {
    if let Some(record) = RECORD.get() {
        record.freeze();
    }
}

pub(in crate::gpu::native_frame) fn since_start() -> Option<Duration> {
    Some(RECORD.get()?.started.elapsed())
}

pub(in crate::gpu::native_frame) fn fault_buffer_matches(lo: u64, hi: u64, write: bool) -> Option<String> {
    let record = RECORD.get()?;
    record.frozen.load(Ordering::Acquire).then(|| record.match_buffers(lo, hi, write))
}

pub(in crate::gpu::native_frame) fn dump(mut log: impl FnMut(&str)) {
    if let Some(record) = RECORD.get() {
        // Also covers a backend whose startup finished during the loss funnel.
        record.freeze();
        record.dump(log);
    } else {
        log("NFRAME LOSS no native submit record was initialized");
    }
}

impl LossRecord {
    fn new(game: (usize, usize), side: (usize, usize), bind: (usize, usize)) -> Self {
        Self {
            frozen: AtomicBool::new(false),
            started: Instant::now(),
            lanes: std::array::from_fn(|i| Mutex::new(Lane::new(match timeline(i) {
                Timeline::Queue(_) => game,
                Timeline::GraphicsSide(_) => side,
                Timeline::SparseBind => bind,
            }))),
            active: Default::default(),
        }
    }

    fn write(&self, timeline: Timeline) -> Option<MutexGuard<'_, Lane>> {
        if self.frozen.load(Ordering::Acquire) {
            return None;
        }
        let lane = self.lanes[index(timeline)].lock();
        // A write already holding this guard can finish. No guard is held
        // across a driver call or a callback into the engine.
        (!self.frozen.load(Ordering::Acquire)).then_some(lane)
    }

    pub(super) fn emit(&self, at: Occurrence, cmd: CmdId, command: Command, operands: impl Iterator<Item = Operand>, operand_count: usize) -> Option<Emitted> {
        self.write(at.batch.timeline)?.emit(at, cmd, command, operands, operand_count)
    }

    pub(super) fn open(&self, batch: Batch, cmd: CmdId) {
        let Some(active) = self.active.get(index(batch.timeline)) else { return };
        if let Some(mut lane) = self.write(batch.timeline)
            && let Some(row) = lane.boundary(batch.value)
        {
            row.cmd = Some(cmd);
            lane.recording = Some((cmd, batch.value));
            active.store(cmd, Ordering::Release);
        }
    }

    fn emit_on_cmd(&self, cmd: CmdId, at: Option<At>, command: Command, operands: &[Operand]) -> Option<Emitted> {
        if cmd == 0 {
            return None;
        }
        let i = self.active.iter().position(|raw| raw.load(Ordering::Acquire) == cmd)?;
        let timeline = timeline(i);
        let mut lane = self.write(timeline)?;
        let (active, value) = lane.recording?;
        if active != cmd {
            return None;
        }
        let occurrence = Occurrence { batch: Batch { timeline, value }, at, recording: None };
        lane.emit(occurrence, cmd, command, operands.iter().copied(), operands.len())
    }

    fn publish(&self, token: Emitted, result: Result<(), &'static str>) {
        let Some(mut lane) = self.write(token.timeline) else { return };
        let Some(i) = token.serial.checked_sub(lane.first_serial) else { return };
        if let Some(row) = lane.rows.get_mut(i as usize) {
            row.publication = Some(result);
        }
    }

    pub(super) fn close(&self, batch: Batch, cmd: Option<CmdId>, edges: Edges) {
        if let Some(mut lane) = self.write(batch.timeline)
            && let Some(row) = lane.boundary(batch.value)
        {
            row.cmd = cmd;
            row.edges = edges;
            row.submit = Submit::Closed;
            if lane.recording.is_some_and(|(_, value)| value == batch.value) {
                lane.recording = None;
                self.active[index(batch.timeline)].store(0, Ordering::Release);
            }
        }
    }

    pub(super) fn end(&self, batch: Batch, result: Result<(), vk::Result>) {
        if let Some(mut lane) = self.write(batch.timeline)
            && let Some(row) = lane.boundary(batch.value)
        {
            row.ended = Some(result.err().unwrap_or(vk::Result::SUCCESS));
        }
    }

    pub(super) fn attempt(&self, timeline: Timeline, items: impl Iterator<Item = (u64, Option<CmdId>, Edges)>, queue: PhysicalQueue) {
        if let Some(mut lane) = self.write(timeline) {
            let at = self.started.elapsed();
            for (value, cmd, edges) in items {
                if let Some(row) = lane.boundary(value) {
                    row.cmd = cmd;
                    row.edges = edges;
                    row.queue = Some(queue);
                    row.submit = Submit::InCall;
                    row.attempted_at = Some(at);
                }
            }
        }
    }

    pub(super) fn result(&self, timeline: Timeline, values: impl Iterator<Item = u64>, result: Result<(), vk::Result>) {
        let at = self.started.elapsed();
        if let Some(mut lane) = self.write(timeline) {
            for value in values {
                if result.is_ok() {
                    lane.progress.accepted = lane.progress.accepted.max(value);
                }
                if let Some(row) = lane.boundary(value) {
                    row.submit = Submit::Returned(result.err().unwrap_or(vk::Result::SUCCESS));
                    row.returned_at = Some(at);
                }
            }
        }
    }

    pub(super) fn sample(&self, timeline: Timeline, value: u64) {
        let sampled = self.started.elapsed();
        if let Some(mut lane) = self.write(timeline) {
            // Concurrent Vulkan readers can finish in either host order.
            if value > lane.progress.reached || (value == lane.progress.reached && lane.progress.at < Some(sampled)) {
                lane.progress.reached = value;
                lane.progress.at = Some(sampled);
            }
        }
    }

    pub(super) fn cpu_published(&self, timeline: Timeline, value: u64) {
        if let Some(mut lane) = self.write(timeline) {
            lane.progress.published = lane.progress.published.max(value);
        }
    }

    fn freeze(&self) {
        self.frozen.store(true, Ordering::Release);
    }

    fn match_buffers(&self, lo: u64, hi: u64, write: bool) -> String {
        use std::fmt::Write;

        let mut evidence = String::new();
        let mut count = 0;
        for (i, lane) in self.lanes.iter().enumerate() {
            let lane = lane.lock();
            for row in lane.rows.iter().filter(|row| row.at.batch.value > lane.progress.reached) {
                let batch = row.at.batch;
                let boundary = &lane.boundaries[(batch.value % lane.boundaries.len() as u64) as usize];
                if boundary.value != batch.value || !matches!(boundary.submit, Submit::Returned(vk::Result::SUCCESS) | Submit::InCall) {
                    continue;
                }
                for operand in row.operands.iter().flatten().chain(row.command.descriptors.iter()) {
                    let Operand::Buffer { handle, generation, address: Some(base), offset, bytes, write: stores } = *operand else { continue };
                    // A writable binding can also be read. For a write fault, a
                    // read-only binding cannot supply the destination.
                    if write && !stores {
                        continue;
                    }
                    let Some(start) = base.checked_add(offset) else { continue };
                    let Some(end) = bytes.checked_sub(1).and_then(|len| start.checked_add(len)) else { continue };
                    if start <= hi && lo <= end {
                        count += 1;
                        if count <= FAULT_MATCH_CAP {
                            let t = timeline(i);
                            let _ = write!(evidence, " [{t:?}/{}/{} {} {:?} buffer={handle:#x} gen={generation:?} span={start:#x}..={end:#x}]",
                                batch.value, row.ordinal, row.command.kind, boundary.submit);
                        }
                    }
                }
            }
        }
        format!("retained bound-span overlaps={count} shown={}; effective GPU operand unknown{evidence}", count.min(FAULT_MATCH_CAP))
    }

    fn dump(&self, mut log: impl FnMut(&str)) {
        // The caller froze us at the loss funnel. Only the diagnostic locks
        // are acquired here, including when the caller owns a queue lock.
        let progress: [Progress; TIMELINES] = std::array::from_fn(|i| self.lanes[i].lock().progress);
        let producers: [Vec<(u64, Submit)>; TIMELINES] = std::array::from_fn(|i| {
            let lane = self.lanes[i].lock();
            let mut rows: Vec<_> = lane.boundaries.iter().filter(|b| b.value > progress[i].reached).map(|b| (b.value, b.submit)).collect();
            rows.sort_unstable_by_key(|r| r.0);
            rows
        });
        log("NFRAME LOSS accepted batches above the last sampled counter are candidates; stale samples and calls in progress are possible");
        for (i, p) in progress.iter().enumerate() {
            let lane = self.lanes[i].lock();
            let t = timeline(i);
            let gap = &lane.evicted_unreached;
            let at_us = p.at.map(|at| at.as_micros());
            log(&format!("NFRAME LOSS progress {t:?} last_reached={} sampled_us={at_us:?} accepted={} cpu_published={} boundary_overflow={} displaced_values={}..={}",
                p.reached, p.accepted, p.published, gap.count, gap.first, gap.last));
            let mut retained: Vec<_> = lane.boundaries.iter().filter(|b| b.value > p.reached).collect();
            retained.sort_unstable_by_key(|b| b.value);
            for b in retained.iter().copied() {
                let mode = if t == Timeline::SparseBind { "sparse-bind" } else if b.cmd.is_some() { "command-buffer" } else { "signal-only" };
                let attempted_us = b.attempted_at.map(|at| at.as_micros());
                let returned_us = b.returned_at.map(|at| at.as_micros());
                log(&format!("NFRAME LOSS batch {t:?}/{} mode={mode} cmd={:x?} end={:?} submit={:?} physical={:x?} emissions={} attempted_us={attempted_us:?} returned_us={returned_us:?}",
                    b.value, b.cmd, b.ended, b.submit, b.queue, b.emissions));
                let edge = |dst: Timeline, value: u64, log: &mut dyn FnMut(&str)| {
                    if value != 0 {
                        let producer = index(dst);
                        let reached = progress[producer].reached >= value;
                        let rows = &producers[producer];
                        let submit = rows.binary_search_by_key(&value, |r| r.0).ok().map(|row| rows[row].1);
                        log(&format!("NFRAME LOSS wait {t:?}/{} <- {dst:?}/{value} observed_reached={reached} retained_submit={submit:?}", b.value));
                    }
                };
                for (slot, (&game, &side)) in b.edges.game.iter().zip(&b.edges.side).enumerate() {
                    edge(Timeline::Queue(slot), game, &mut log);
                    edge(Timeline::GraphicsSide(slot), side, &mut log);
                }
                if let Some((slot, value)) = b.edges.side_after {
                    edge(Timeline::Queue(slot), value, &mut log);
                }
                if let Some(value) = b.edges.bind {
                    edge(Timeline::SparseBind, value, &mut log);
                }
            }
            let mut ordinals = vec![0; lane.boundaries.len()];
            for row in lane.rows.iter().filter(|r| r.at.batch.value > p.reached) {
                let v = row.at.batch.value;
                let slot = (v % ordinals.len() as u64) as usize;
                let first = &mut ordinals[slot];
                if lane.boundaries[slot].value == v {
                    omitted(t, v, *first, row.ordinal, &mut log);
                    *first = row.ordinal + 1;
                }
                log(&format!("NFRAME LOSS emitted {t:?}/{v}/{} cmd={:#x} engine_id={:x?} at={:x?} recording={:?} command={:x?} operands={:x?} omitted_operands={} publication={:?}",
                    row.ordinal, row.cmd, row.at.at.map(|a| a.cmd()), row.at.at, row.at.recording, row.command, row.operands, row.omitted_operands, row.publication));
            }
            for b in retained {
                let first = ordinals[(b.value % ordinals.len() as u64) as usize];
                omitted(t, b.value, first, b.emissions, &mut log);
            }
        }
    }
}

fn omitted(t: Timeline, v: u64, first: u64, end: u64, log: &mut dyn FnMut(&str)) {
    if first < end {
        log(&format!("NFRAME LOSS omitted {t:?}/{v} ordinals={first}..{end} count={}", end - first));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{effects::SparseHost, submit::{Backend, BackendError, Cfg, Effect, Spine, SubmitItem, Stop, name}};
    use std::sync::{Arc, atomic::AtomicU64};

    const QUEUE: PhysicalQueue = PhysicalQueue { family: Some(2), raw: 0xabc };

    struct FakeDevice {
        loss: LossRecord,
        counters: [AtomicU64; MAX_QUEUES],
        refuse_slot: Option<usize>,
    }

    impl Backend for FakeDevice {
        fn reset_pool(&self, _: usize, _: usize) -> Result<(), BackendError> { Ok(()) }
        fn begin_cmd(&self, slot: usize, _: usize) -> Result<CmdId, BackendError> { Ok(70 + slot as u64) }
        fn wait_barrier(&self, _: CmdId) {}
        fn wait_any(&self, _: &[(usize, u64)], _: Duration) -> Result<(), BackendError> { Ok(()) }

        fn note_opened(&self, slot: usize, value: u64, cmd: CmdId) {
            self.loss.open(batch(slot, value), cmd);
        }

        fn note_closed(&self, slot: usize, item: SubmitItem) {
            self.loss.close(batch(slot, item.value), item.cmd, Edges { game: item.waits, ..Edges::default() });
        }

        fn submit(&self, slot: usize, items: &[SubmitItem]) -> Result<(), BackendError> {
            let timeline = Timeline::Queue(slot);
            self.loss.attempt(timeline, items.iter().map(|i| (i.value, i.cmd, Edges { game: i.waits, ..Edges::default() })), QUEUE);
            let result = if self.refuse_slot == Some(slot) { Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) } else { Ok(()) };
            self.loss.result(timeline, items.iter().map(|i| i.value), result);
            result.map_err(|result| BackendError::Vulkan { api: "vkQueueSubmit2", result, item: None })
        }

        fn value(&self, slot: usize) -> Result<u64, BackendError> {
            let value = self.counters[slot].load(Ordering::Relaxed);
            self.loss.sample(Timeline::Queue(slot), value);
            Ok(value)
        }

        fn note_cpu_published(&self, slot: usize, value: u64) {
            self.loss.cpu_published(Timeline::Queue(slot), value);
        }
    }

    fn fake(refuse_slot: Option<usize>) -> (Arc<FakeDevice>, Arc<Spine>, Arc<SparseHost>) {
        let device = Arc::new(FakeDevice {
            loss: LossRecord::new((8, 8), (4, 4), (4, 4)),
            counters: Default::default(), refuse_slot,
        });
        let host = Arc::new(SparseHost::new());
        let spine = Spine::new(device.clone(), host.clone(), Cfg::default());
        (device, spine, host)
    }

    fn batch(slot: usize, value: u64) -> Batch {
        Batch { timeline: Timeline::Queue(slot), value }
    }

    fn snapshot(record: &LossRecord) -> String {
        record.freeze();
        let mut out = Vec::new();
        record.dump(|line| out.push(line.to_string()));
        out.join("\n")
    }

    #[test]
    fn lossrec_same_signal_two_queues_and_failed_signal_only_waiter() {
        let (device, spine, _) = fake(Some(1));
        let gfx = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let work = spine.attach(0x28, "compute").unwrap();
        assert_eq!((gfx, work), (0, 1));
        spine.open_cmd(gfx).unwrap();
        assert_eq!(spine.flush(gfx), Ok(1));
        spine.gpu_wait(work, gfx, 1).unwrap();
        assert_eq!(spine.flush(work), Err(Stop(name::STOP_SUBMIT_FAILED)));
        let log = snapshot(&device.loss);
        assert!(log.contains("batch Queue(0)/1 mode=command-buffer cmd=Some(46) end=None submit=Returned(SUCCESS)"), "{log}");
        assert!(log.contains("batch Queue(1)/1 mode=signal-only cmd=None end=None submit=Returned(ERROR_OUT_OF_DEVICE_MEMORY)"), "{log}");
        assert!(log.contains("wait Queue(1)/1 <- Queue(0)/1 observed_reached=false"), "{log}");
        assert_eq!(device.loss.lanes[index(Timeline::Queue(1))].lock().progress.accepted, 0);
    }

    #[test]
    fn lossrec_clean_completion_publishes_normal_effects_and_retires_candidate() {
        const LABEL: u64 = 0x4000;
        let (device, spine, host) = fake(None);
        let gfx = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        spine.open_cmd(gfx).unwrap();
        assert_eq!(spine.release(gfx, vec![Effect::Label { addr: LABEL, value: 23, wide: false }]), Ok(1));
        assert_eq!(spine.flush(gfx), Ok(1));
        assert_eq!(host.get(LABEL), 0);
        device.counters[gfx].store(1, Ordering::Relaxed);
        // Sampling alone is independent of CPU label publication.
        assert_eq!(device.value(gfx), Ok(1));
        assert_eq!(device.loss.lanes[gfx].lock().progress.published, 0);
        spine.step(Instant::now());
        assert_eq!(spine.done_value(gfx), 1);
        assert_eq!(host.get(LABEL), 23);
        let log = snapshot(&device.loss);
        assert!(log.contains("last_reached=1 sampled_us=Some("), "{log}");
        assert!(log.contains("accepted=1 cpu_published=1"), "{log}");
        assert!(!log.contains("batch Queue(0)/1 "), "{log}");
    }

    #[test]
    fn lossrec_emission_survives_publication_failure_and_records_unknown_operands() {
        let r = LossRecord::new((4, 4), (2, 2), (2, 2));
        let batch = batch(0, 9);
        let at = At { queue: 0, submit: 5, packet: 0x3030, seq: 8 };
        let op = Operation { at, batch, recording: 12, ordinal: 77 };
        let buffer = Operand::Buffer { handle: 7, address: Some(0x5000), generation: Some(2), offset: 8, bytes: 16, write: true };
        let image = Operand::Image { image: 8, view: Some(9), generation: Some(3), aspects: 1, mips: [0, 1], layers: [2, 4], write: true };
        let operands = [buffer, image, image, image, image];
        let command = Command { shaders: [Some(0x55), None], store: [Some(0x56), None], descriptors: Some(buffer),
            work: Some(Work::DispatchIndirect { buffer: 33, offset: 8 }), ..Command::named("dispatch indirect") };
        let token = r.emit(op.into(), 60, command, operands.into_iter(), operands.len()).unwrap();
        r.publish(token, Err("cpu_write_clip_changed"));
        let log = snapshot(&r);
        for part in ["Queue(0)/9/0", "packet: 3030", "recording=Some(12)", "dispatch indirect", "DispatchIndirect", "omitted_operands=1",
            "publication=Some(Err(\"cpu_write_clip_changed\"))", "view: Some(9)", "address: Some(5000)"] {
            assert!(log.contains(part), "missing {part}, {log}");
        }
    }

    #[test]
    fn lossrec_cmd_lookup_tracks_game_side_and_reused_handle() {
        let (device, spine, _) = fake(None);
        let gfx = spine.attach(crate::gpu::GFX, "gfx").unwrap();
        let cmd = spine.open_cmd(gfx).unwrap();
        let a = At { queue: crate::gpu::GFX, submit: 5, packet: 0x3030, seq: 8 };
        let log_cmd = |cmd, at, kind| device.loss.emit_on_cmd(cmd, at, Command::named(kind), &[]);
        assert!(log_cmd(cmd, Some(a), "game copy").is_some());
        assert_eq!(spine.flush(gfx), Ok(1));
        assert!(log_cmd(cmd, None, "closed game").is_none());
        assert_eq!(spine.open_cmd(gfx), Ok(cmd)); // The fake backend reuses every checkout's handle.
        assert!(log_cmd(cmd, None, "next game copy").is_some());

        let side = Timeline::GraphicsSide(1);
        let one = Batch { timeline: side, value: 1 };
        let two = Batch { timeline: side, value: 2 };
        device.loss.open(one, 0x100);
        assert!(log_cmd(0x100, None, "side clear").is_some());
        device.loss.open(two, 0x101);
        device.loss.close(one, Some(0x100), Edges::default()); // Older side closed at submit.
        assert!(log_cmd(0x100, None, "closed side").is_none());
        assert!(log_cmd(0x101, None, "side refill").is_some());
        assert!(log_cmd(0, None, "null").is_none());
        let log = snapshot(&device.loss);
        for part in ["emitted Queue(0)/1/0", "emitted Queue(0)/2/0", "packet: 3030",
            "emitted GraphicsSide(1)/1/0", "emitted GraphicsSide(1)/2/0", "side refill"] {
            assert!(log.contains(part), "missing {part}, {log}");
        }
    }

    #[test]
    fn lossrec_fault_spans_link_only_possible_buffer_accesses_and_cap_output() {
        let r = LossRecord::new((8, 32), (2, 2), (2, 2));
        let read = 0x3_1021_3000;
        let write = 0xffff_ffff_0000_3000;
        let read_binding = Operand::Buffer { handle: 10, generation: None, address: Some(read - 8),
            offset: 8, bytes: 4, write: false };
        let write_binding = Operand::Buffer { handle: 11, generation: Some(2), address: Some(write),
            offset: 0xffc, bytes: 4, write: true };
        let out_of_page = Operand::Buffer { handle: 12, generation: None, address: Some(write),
            offset: 0x1000, bytes: 4, write: true };
        let record = |value, kind, binding| {
            r.emit(batch(0, value).into(), 60, Command::named(kind), [binding].into_iter(), 1).unwrap();
        };
        record(1, "observed", write_binding);
        record(2, "reader", read_binding);
        record(2, "another reader", Operand::Buffer { handle: 13, generation: None, address: Some(write),
            offset: 0, bytes: 8, write: false });
        record(2, "other page", out_of_page);
        record(2, "unknown", Operand::Buffer { handle: 14, generation: None, address: None,
            offset: write, bytes: 4, write: true });
        record(2, "overflow", Operand::Buffer { handle: 15, generation: None, address: Some(u64::MAX),
            offset: write + 1, bytes: 4, write: true });
        for _ in 0..17 {
            record(3, "candidate", write_binding);
        }
        record(4, "failed", write_binding);
        record(5, "never attempted", write_binding);
        let timeline = Timeline::Queue(0);
        r.attempt(timeline, (1..=4).map(|value| (value, Some(60), Edges::default())), QUEUE);
        r.result(timeline, [1, 2].into_iter(), Ok(()));
        r.result(timeline, [4].into_iter(), Err(vk::Result::ERROR_DEVICE_LOST));
        r.sample(timeline, 1);
        r.freeze();

        let matches = r.match_buffers(read, read + 0xfff, false);
        assert!(matches.contains("overlaps=1 shown=1"), "{matches}");
        assert!(matches.contains("Queue(0)/2/0 reader Returned(SUCCESS) buffer=0xa"), "{matches}");
        assert!(r.match_buffers(read, read + 0xfff, true).contains("overlaps=0 shown=0"));
        let matches = r.match_buffers(write, write + 0xfff, true);
        assert!(matches.contains("overlaps=17 shown=16"), "{matches}");
        assert!(matches.contains("Queue(0)/3/15 candidate InCall buffer=0xb gen=Some(2)"), "{matches}");
        assert!(matches.contains("span=0xffffffff00003ffc..=0xffffffff00003fff"), "{matches}");
        assert!(!matches.contains("/3/16") && !matches.contains("failed") && !matches.contains("observed"), "{matches}");
    }

    #[test]
    fn lossrec_overflow_marks_missing_ordinals_and_recycles_observed_rows_first() {
        let r = LossRecord::new((4, 2), (2, 2), (2, 2));
        let emit = |v| r.emit(batch(0, v).into(), 80, Command::named("copy"), std::iter::empty(), 0);
        let retired = emit(1).unwrap();
        let kept = emit(2).unwrap();
        assert!(emit(2).is_none());
        r.sample(Timeline::Queue(0), 1);
        assert!(emit(2).is_some());
        r.publish(retired, Err("stale token"));
        r.publish(kept, Ok(()));
        let log = snapshot(&r);
        assert!(log.contains("omitted Queue(0)/2 ordinals=1..2 count=1"), "{log}");
        assert!(log.contains("emitted Queue(0)/2/0"), "{log}");
        assert!(log.contains("emitted Queue(0)/2/2"), "{log}");
        assert!(!log.contains("stale token"), "{log}");
        assert!(emit(3).is_none(), "nothing appends after freeze");
    }

    #[test]
    fn lossrec_side_bind_follow_wait_edges_and_keep_in_call_distinct() {
        let r = LossRecord::new((2, 2), (2, 2), (2, 2));
        let side = Timeline::GraphicsSide(1);
        let bind = Timeline::SparseBind;
        let mut bind_edges = Edges::default();
        bind_edges.side[1] = 2;
        r.attempt(bind, std::iter::once((4, None, bind_edges)), QUEUE);
        let side_edges = Edges { side_after: Some((1, 1)), ..Edges::default() };
        r.attempt(side, std::iter::once((2, Some(7), side_edges)), QUEUE);
        r.result(side, std::iter::once(2), Ok(()));
        r.sample(Timeline::Queue(1), 1);
        let log = snapshot(&r);
        assert!(log.contains("wait SparseBind/4 <- GraphicsSide(1)/2 observed_reached=false"), "{log}");
        assert!(log.contains("wait GraphicsSide(1)/2 <- Queue(1)/1 observed_reached=true"), "{log}");
        assert!(log.contains("batch SparseBind/4 mode=sparse-bind cmd=None end=None submit=InCall"), "{log}");
    }

    #[test]
    fn lossrec_boundary_wrap_names_displaced_live_values() {
        let r = LossRecord::new((2, 2), (2, 2), (2, 2));
        for v in [1, 2, 3, 4] {
            r.close(batch(0, v), None, Edges::default());
        }
        let log = snapshot(&r);
        assert!(log.contains("boundary_overflow=2 displaced_values=1..=2"), "{log}");
        assert!(log.contains("batch Queue(0)/3"), "{log}");
        assert!(log.contains("batch Queue(0)/4"), "{log}");
    }

    #[test]
    fn lossrec_sparse_map_unmap_and_opaque_metadata_keep_their_native_ranges() {
        use crate::gpu::native_frame::submit::binds::ChunkRef;

        let r = LossRecord::new((2, 2), (2, 2), (2, 2));
        let batch = Batch { timeline: Timeline::SparseBind, value: 1 };
        let memory = Some(ChunkRef { chunk: 12, offset: 0x10000 });
        let block = BlockBind { aspect: 1, level: 2, layer: 3, offset: [16, 0, 0], extent: [16, 16, 1], memory };
        let opaque = OpaqueBind { resource_offset: 0x4000, size: 0x1000, memory: None, metadata: true };
        let operands = [Operand::SparseBlock { image: 5, bind: block },
            Operand::SparseBlock { image: 5, bind: BlockBind { memory: None, offset: [32, 0, 0], ..block } },
            Operand::SparseOpaque { image: 5, bind: opaque }];
        let _ = r.emit(batch.into(), 0, Command::named("vkQueueBindSparse"), operands.into_iter(), operands.len());
        r.attempt(batch.timeline, std::iter::once((batch.value, None, Edges::default())), QUEUE);
        r.result(batch.timeline, std::iter::once(batch.value), Ok(()));
        let log = snapshot(&r);
        assert!(log.contains("mode=sparse-bind cmd=None"), "{log}");
        assert!(log.contains("chunk: c, offset: 10000"), "{log}");
        assert!(log.contains("offset: [20, 0, 0], extent: [10, 10, 1], memory: None"), "{log}");
        assert!(log.contains("resource_offset: 4000, size: 1000, memory: None, metadata: true"), "{log}");
    }
}
