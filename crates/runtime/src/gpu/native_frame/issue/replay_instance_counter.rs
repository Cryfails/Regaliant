//! Command-time guest buffer samples for one identified strict saved replay.
//! The diagnostic owns its destination and never supplies an engine input.

use super::arena::write_stamp;
use super::seam::{Arena, BookRef, BufRef, Ctx, Hole, ImageStore, Recorder};
use crate::gpu::native_frame::compute::{
    At, DispatchPacket, GuestRange, REG_PGM_LO, REG_USER_DATA, Verdict, program_address,
};
use crate::gpu::native_frame::{
    hostlife,
    reader::CommandCtx,
    regs::{Regs, Space},
    ring,
    trace::Record,
};
use crate::gpu::vk::ctx;
use ash::vk;

#[path = "replay_count_producer.rs"]
mod count_producer;

const ENV: &str = "RPERF_REPLAY_INSTANCE_COUNTER";
const SELECTOR: &str = "4-2-v6-f2";
const FRAME: usize = 2;
const FLIP: u64 = 6480;
const TRACE_RECORDS: usize = 92;
const TRACE_BYTES: usize = 444_968;
// SHA-1 of parsed record fields in capture order, excluding container padding.
const TRACE_ID: [u8; 20] = [
    0x14, 0x79, 0x55, 0x4d, 0x97, 0xd7, 0xd4, 0xb3, 0xf1, 0xa6, 0x49, 0xd1, 0x7e, 0xb0, 0xcf, 0xa9,
    0x4c, 0x9b, 0x1d, 0x50,
];

const fn range(base: u64, len: u64) -> GuestRange {
    GuestRange { base, len }
}

const GRID: GuestRange = range(0x1008_17fd80, 12);
const COUNTERS: GuestRange = range(0x1139_77feac, 8);
const HISTOGRAM: GuestRange = range(0x1139_77feb8, 68);
const ARGUMENT: GuestRange = range(0x101e_37faa0, 16);
const ARGUMENT_BASE: u64 = ARGUMENT.base - 0x80;
const COUNTER_DESC: [u32; 4] = [0x3977_fea0, 0x0004_0011, 0x1c, 0x5204];
const ARGUMENT_DESC: [u32; 4] = [0x1e37_fa20, 0x0004_0010, 0x44, 0x14004];
const NESTED_TABLE: u64 = 0x102b_7a5170;

const DISPATCHES: [At; 3] = [
    At {
        queue: 80,
        submit: 1,
        seq: 10076,
        packet: 0x102b_6c53a4,
    },
    At {
        queue: 80,
        submit: 1,
        seq: 10092,
        packet: 0x102b_6c54c0,
    },
    At {
        queue: 80,
        submit: 1,
        seq: 10255,
        packet: 0x102b_6c61bc,
    },
];
const PROGRAMS: [u64; 3] = [0x1008_a93000, 0x1008_a7d100, 0x1008_a94500];
const DRAWS: [At; 2] = [
    At {
        queue: crate::gpu::GFX,
        submit: 28,
        seq: 11211,
        packet: 0x1342_d04cb0,
    },
    At {
        queue: crate::gpu::GFX,
        submit: 28,
        seq: 11244,
        packet: 0x1342_d04f58,
    },
];

struct Sample {
    name: &'static str,
    guest: GuestRange,
    offset: usize,
}

struct Checkpoint {
    step: usize,
    pre: bool,
    samples: &'static [Sample],
}

const CHECKPOINTS: [Checkpoint; 5] = [
    Checkpoint {
        step: 0,
        pre: true,
        samples: &[
            Sample {
                name: "grid",
                guest: GRID,
                offset: 0,
            },
            Sample {
                name: "counters_3_4",
                guest: COUNTERS,
                offset: 12,
            },
            Sample {
                name: "histogram_0_16",
                guest: HISTOGRAM,
                offset: 20,
            },
        ],
    },
    Checkpoint {
        step: 0,
        pre: false,
        samples: &[Sample {
            name: "counters_3_4",
            guest: COUNTERS,
            offset: 88,
        }],
    },
    Checkpoint {
        step: 1,
        pre: false,
        samples: &[Sample {
            name: "histogram_0_16",
            guest: HISTOGRAM,
            offset: 96,
        }],
    },
    Checkpoint {
        step: 2,
        pre: true,
        samples: &[Sample {
            name: "histogram_0_16",
            guest: HISTOGRAM,
            offset: 164,
        }],
    },
    Checkpoint {
        step: 2,
        pre: false,
        samples: &[Sample {
            name: "argument",
            guest: ARGUMENT,
            offset: 232,
        }],
    },
];

const PAYLOAD: usize = 248;
#[cfg(test)]
const READBACK_BYTES: usize = PAYLOAD + 4 * CHECKPOINTS.len();
const READY: u32 = 0x494e_5354;

struct InstanceProbe {
    completed: usize,
    drawn: usize,
    before_stamp: u64,
    gap: Option<(At, &'static str)>,
    buffer: Option<Readback>,
}

impl InstanceProbe {
    fn new() -> Self {
        Self {
            completed: 0,
            drawn: 0,
            before_stamp: 0,
            gap: None,
            buffer: None,
        }
    }

    pub(super) fn dispatch_index(&self, at: At) -> Option<usize> {
        self.gap
            .is_none()
            .then(|| command_index(&DISPATCHES, at))
            .flatten()
    }

    pub(super) fn before(
        &mut self,
        step: usize,
        at: At,
        d: &DispatchPacket,
        regs: &Regs,
        cx: &mut Ctx<'_>,
    ) {
        let book = cx
            .unrun
            .book()
            .expect("strict saved replay has a writer book");
        let sources = Sources {
            arena: cx.io.arena,
            images: &*cx.images,
            book,
        };
        let result = (|| {
            if step != self.completed || self.drawn != 0 || at != DISPATCHES[step] {
                return Err("dispatch_identity_or_order");
            }
            if !dispatch_matches(step, d, regs, &sources) {
                return Err("dispatch_binding");
            }
            self.before_stamp = write_stamp();
            if let Some(index) = CHECKPOINTS.iter().position(|c| c.step == step && c.pre) {
                self.record(index, &sources, cx.io.rec)?;
            }
            Ok(())
        })();
        if let Err(reason) = result {
            self.gap = Some((at, reason));
        }
    }

    pub(super) fn after(
        &mut self,
        step: usize,
        at: At,
        verdict: Verdict,
        tainted: bool,
        sources: Sources<'_>,
        rec: &mut dyn Recorder,
    ) {
        if self.gap.is_some() {
            return;
        }
        let result = healthy(verdict, tainted).and_then(|()| {
            let index = CHECKPOINTS
                .iter()
                .position(|c| c.step == step && !c.pre)
                .unwrap();
            self.record(index, &sources, rec)
        });
        match result {
            Ok(()) => self.completed += 1,
            Err(reason) => self.gap = Some((at, reason)),
        }
    }

    pub(super) fn draw(&mut self, at: At, c: &CommandCtx<'_>, verdict: Verdict, tainted: bool) {
        let Some(i) = command_index(&DRAWS, at) else {
            return;
        };
        if self.gap.is_some() {
            return;
        }
        let reason = if self.completed != DISPATCHES.len()
            || self.drawn != i
            || at != DRAWS[i]
            || c.opcode != crate::hle::libs::agc_cmd::op::DRAW_INDIRECT
            || c.predicated
            || c.bases_unknown & 1 != 0
            || c.instance_ids.is_some()
            || c.draw_indirect_base != ARGUMENT_BASE
            || c.payload != [0x80, 0, 0, 2]
        {
            Some("draw_identity_or_order")
        } else {
            healthy(verdict, tainted).err()
        };
        if let Some(reason) = reason {
            self.gap = Some((at, reason));
        } else {
            self.drawn += 1;
        }
    }

    fn record(
        &mut self,
        index: usize,
        sources: &Sources<'_>,
        rec: &mut dyn Recorder,
    ) -> Result<(), &'static str> {
        if rec.failed().is_some() || hostlife::is_lost() {
            return Err("recorder_unhealthy");
        }
        let checkpoint = &CHECKPOINTS[index];
        let mut buffers = [None; 3];
        for (sample, buffer) in checkpoint.samples.iter().zip(&mut buffers) {
            let written_after = if !checkpoint.pre {
                Some(self.before_stamp)
            } else {
                (sample.guest == GRID).then_some(0)
            };
            *buffer = Some(sources.locate(sample.guest, written_after)?);
        }
        if self.buffer.is_none() {
            self.buffer = Some(Readback::new(PAYLOAD, CHECKPOINTS.len())?);
        }
        let cmd = rec.cmd();
        if cmd == vk::CommandBuffer::null() || rec.failed().is_some() {
            return Err("recorder_unhealthy");
        }
        self.buffer
            .as_ref()
            .unwrap()
            .record(cmd, index, checkpoint.samples, &buffers);
        Ok(())
    }

    /// Called only after the final successful replay wait and its strict resolver checks.
    pub(super) fn after_fence(&self, gpu_holes: &[Hole]) {
        if hostlife::is_lost() {
            frame_gap(FRAME, "device_lost");
            return;
        }
        if let Err((at, reason)) = coverage(self.gap, self.completed, self.drawn, gpu_holes) {
            println!(
                "INSTANCE_COUNTER frame={FRAME} gap={reason} queue={} submit={} seq={} packet={:#x}",
                at.queue, at.submit, at.seq, at.packet
            );
            return;
        }
        let Some(buffer) = &self.buffer else {
            frame_gap(FRAME, "missing_readback");
            return;
        };
        let bytes = unsafe { buffer.bytes() };
        if let Some((index, _)) = CHECKPOINTS
            .iter()
            .enumerate()
            .find(|(i, _)| !ready(bytes, PAYLOAD, *i))
        {
            println!("INSTANCE_COUNTER frame={FRAME} gap=checkpoint_unready checkpoint={index}");
            return;
        }
        use std::fmt::Write as _;
        let mut text = String::new();
        for checkpoint in &CHECKPOINTS {
            let at = DISPATCHES[checkpoint.step];
            let phase = if checkpoint.pre { "pre" } else { "post" };
            for sample in checkpoint.samples {
                let _ = write!(
                    text,
                    "INSTANCE_COUNTER frame={FRAME} queue={} submit={} seq={} packet={:#x} phase={phase} range={} guest={:#x} bytes={} words=",
                    at.queue,
                    at.submit,
                    at.seq,
                    at.packet,
                    sample.name,
                    sample.guest.base,
                    sample.guest.len
                );
                let end = sample.offset + sample.guest.len as usize;
                for word in bytes[sample.offset..end].chunks_exact(4) {
                    let _ = write!(text, "{:08x}", u32::from_le_bytes(word.try_into().unwrap()));
                }
                text.push('\n');
            }
        }
        print!(
            "{text}INSTANCE_COUNTER frame={FRAME} fenced=1 checkpoints=5 records=7 bytes={PAYLOAD} clean_draws=11211,11244\n"
        );
    }
}

pub(super) struct Probe(ProbeKind);

enum ProbeKind {
    Instance(InstanceProbe),
    Count(count_producer::Probe),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Selection {
    Instance,
    Count,
}

impl Selection {
    fn parse(value: Option<&std::ffi::OsStr>) -> Result<Option<Self>, &'static str> {
        match value {
            None => Ok(None),
            Some(value) => match value.to_str() {
                Some(SELECTOR) => Ok(Some(Self::Instance)),
                Some(count_producer::SELECTOR) => Ok(Some(Self::Count)),
                _ => Err("selector"),
            },
        }
    }

    fn enabled(
        self,
        strict: bool,
        frame: usize,
        flip: Option<u64>,
        trace: &[Record],
    ) -> Result<(), &'static str> {
        if !strict {
            return Err("need_strict_single_frame");
        }
        let (expected_flip, records, bytes, id) = match self {
            Self::Instance => (FLIP, TRACE_RECORDS, TRACE_BYTES, TRACE_ID),
            Self::Count => (
                count_producer::FLIP,
                count_producer::TRACE_RECORDS,
                count_producer::TRACE_BYTES,
                count_producer::TRACE_ID,
            ),
        };
        if frame != FRAME
            || flip != Some(expected_flip)
            || trace_id(trace, records, bytes) != Some(id)
        {
            return Err("capture_identity");
        }
        Ok(())
    }

    fn gap(self, frame: usize, reason: &str) {
        match self {
            Self::Instance => frame_gap(frame, reason),
            Self::Count => count_producer::frame_gap(frame, reason),
        }
    }
}

impl Probe {
    pub(super) fn request(
        strict_single_frame: bool,
        frame: usize,
        flip: Option<u64>,
        trace: &[Record],
    ) -> Option<Box<Self>> {
        let request = std::env::var_os(ENV);
        let selected = match Selection::parse(request.as_deref()) {
            Ok(selection) => selection?,
            Err(reason) => {
                frame_gap(frame, reason);
                return None;
            }
        };
        if let Err(reason) = selected.enabled(strict_single_frame, frame, flip, trace) {
            selected.gap(frame, reason);
            return None;
        }
        Some(Box::new(Self(match selected {
            Selection::Instance => ProbeKind::Instance(InstanceProbe::new()),
            Selection::Count => ProbeKind::Count(count_producer::Probe::default()),
        })))
    }

    pub(super) fn frame_gap(&self, frame: usize, reason: &str) {
        let selected = match self.0 {
            ProbeKind::Instance(_) => Selection::Instance,
            ProbeKind::Count(_) => Selection::Count,
        };
        selected.gap(frame, reason);
    }

    pub(super) fn dispatch_index(&self, at: At) -> Option<usize> {
        match &self.0 {
            ProbeKind::Instance(probe) => probe.dispatch_index(at),
            ProbeKind::Count(probe) => probe.dispatch_index(at),
        }
    }

    pub(super) fn before(
        &mut self,
        step: usize,
        at: At,
        d: &DispatchPacket,
        program: u64,
        regs: &Regs,
        cx: &mut Ctx<'_>,
    ) {
        match &mut self.0 {
            ProbeKind::Instance(probe) => probe.before(step, at, d, regs, cx),
            ProbeKind::Count(probe) => probe.before(step, at, d, program, regs, cx),
        }
    }

    pub(super) fn after(
        &mut self,
        step: usize,
        at: At,
        verdict: Verdict,
        tainted: bool,
        sources: Sources<'_>,
        rec: &mut dyn Recorder,
    ) {
        match &mut self.0 {
            ProbeKind::Instance(probe) => probe.after(step, at, verdict, tainted, sources, rec),
            ProbeKind::Count(probe) => probe.after(step, at, verdict, tainted, sources, rec),
        }
    }

    pub(super) fn draw(&mut self, at: At, c: &CommandCtx<'_>, verdict: Verdict, tainted: bool) {
        if let ProbeKind::Instance(probe) = &mut self.0 {
            probe.draw(at, c, verdict, tainted);
        }
    }

    pub(super) fn after_fence(&self, gpu_holes: &[Hole]) {
        match &self.0 {
            ProbeKind::Instance(probe) => probe.after_fence(gpu_holes),
            ProbeKind::Count(probe) => probe.after_fence(gpu_holes),
        }
    }
}

fn frame_gap(frame: usize, reason: &str) {
    println!("INSTANCE_COUNTER frame={frame} gap={reason}");
}

fn trace_id(trace: &[Record], records: usize, bytes: usize) -> Option<[u8; 20]> {
    if trace.len() != records {
        return None;
    }
    let len = trace.iter().try_fold(0usize, |n, r| {
        n.checked_add(20)?
            .checked_add(r.words.len().checked_mul(4)?)
    })?;
    if len != bytes {
        return None;
    }
    let mut canonical = Vec::with_capacity(len);
    for r in trace {
        canonical.extend(r.queue.to_le_bytes());
        canonical.extend(r.kind.to_le_bytes());
        canonical.extend(r.base.to_le_bytes());
        canonical.extend((r.words.len() as u32).to_le_bytes());
        for &word in &r.words {
            canonical.extend(word.to_le_bytes());
        }
    }
    Some(sce_elf::nid::sha1(&canonical))
}

fn command_index(commands: &[At], at: At) -> Option<usize> {
    commands
        .iter()
        .position(|c| c.queue == at.queue && c.seq == at.seq)
}

fn healthy(verdict: Verdict, tainted: bool) -> Result<(), &'static str> {
    match verdict {
        Verdict::Skip(reason) | Verdict::SkipDetail(reason, _) => Err(reason),
        Verdict::Done if tainted => Err("command_tainted"),
        Verdict::Done => Ok(()),
    }
}

fn coverage(
    gap: Option<(At, &'static str)>,
    complete: usize,
    draws: usize,
    gpu_holes: &[Hole],
) -> Result<(), (At, &'static str)> {
    if let Some(gap) = gap {
        return Err(gap);
    }
    if let Some(at) = DISPATCHES.get(complete) {
        return Err((*at, "missing_dispatch"));
    }
    if let Some(at) = DRAWS.get(draws) {
        return Err((*at, "missing_draw"));
    }
    for hole in gpu_holes {
        if hole.name == ring::RING_OVERFLOW {
            return Err((DISPATCHES[0], "ring_overflow"));
        }
        // Fenced ring entries identify the command by queue and sequence.
        if let Some(at) = hole.at
            && (command_index(&DISPATCHES, at).is_some() || command_index(&DRAWS, at).is_some())
        {
            return Err((at, "command_fenced_hole"));
        }
    }
    Ok(())
}

pub(super) struct Sources<'a> {
    pub(super) arena: &'a dyn Arena,
    pub(super) images: &'a dyn ImageStore,
    pub(super) book: BookRef<'a>,
}

impl Sources<'_> {
    fn locate(
        &self,
        guest: GuestRange,
        written_after: Option<u64>,
    ) -> Result<BufRef, &'static str> {
        if self.book.covers(guest)
            || self.arena.non_resident(guest)
            || self.arena.unordered_sparse_map(guest, false)
            || self.images.guest_sync_owed(self.arena, guest)
        {
            return Err("source_unproved");
        }
        if let Some(stamp) = written_after {
            if !self.arena.gpu_written_newer(guest, stamp) {
                return Err("source_write_unproved");
            }
        } else if self.arena.save_hole(guest).is_some() && !self.arena.gpu_written_newer(guest, 0) {
            return Err("source_save_hole");
        }
        let src = self.arena.locate(guest)?;
        if src.buffer == vk::Buffer::null() || src.offset & 3 != 0 || src.len != guest.len {
            return Err("source_placement");
        }
        Ok(src)
    }
}

fn dispatch_matches(step: usize, d: &DispatchPacket, regs: &Regs, source: &Sources<'_>) -> bool {
    let expected_groups = [None, Some([128, 1, 1]), Some([1, 1, 1])];
    if d.predicated
        || d.initiator != 0x41
        || d.groups != expected_groups[step]
        || d.indirect != (step == 0).then_some(GRID)
        || !regs.proven(Space::Sh, REG_PGM_LO)
        || !regs.proven(Space::Sh, REG_PGM_LO + 1)
        || program_address(regs) != PROGRAMS[step]
    {
        return false;
    }
    let sh = |index| {
        let reg = REG_USER_DATA + index;
        regs.proven(Space::Sh, reg)
            .then(|| regs.get(Space::Sh, reg))
    };
    let desc = |at, expected: &[u32]| {
        expected
            .iter()
            .enumerate()
            .all(|(i, &word)| sh(at + i as u32) == Some(word))
    };
    if step != 0 {
        return desc(0, &COUNTER_DESC) && (step != 2 || desc(4, &ARGUMENT_DESC));
    }
    if sh(12) != Some(NESTED_TABLE as u32) || sh(13) != Some((NESTED_TABLE >> 32) as u32) {
        return false;
    }
    let guest = range(NESTED_TABLE + 16, 16);
    let mut bytes = [0; 16];
    source.arena.save_hole(guest).is_none()
        && source.locate(guest, None).is_ok()
        && source.arena.read(guest, &mut bytes).is_ok()
        && bytes
            .chunks_exact(4)
            .zip(COUNTER_DESC)
            .all(|(w, expected)| w == expected.to_le_bytes())
}

struct Readback {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    payload: usize,
    size: usize,
}

// The world mutex serializes recording. Only the replay thread reads after
// the fence, and on abort World drops its recorder before this allocation.
unsafe impl Send for Readback {}

impl Readback {
    fn new(payload: usize, checkpoints: usize) -> Result<Self, &'static str> {
        let size = payload + 4 * checkpoints;
        let (buffer, memory, mapped) = ctx()
            .host_buffer(size as u64, vk::BufferUsageFlags::TRANSFER_DST)
            .map_err(|_| "host_allocation")?;
        unsafe { mapped.add(payload).write_bytes(0, size - payload) };
        Ok(Self {
            buffer,
            memory,
            mapped,
            payload,
            size,
        })
    }

    /// The caller must have completed the final successful fence.
    unsafe fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.mapped, self.size) }
    }

    fn record(
        &self,
        cmd: vk::CommandBuffer,
        index: usize,
        samples: &[Sample],
        buffers: &[Option<BufRef>],
    ) {
        let device = &ctx().device;
        let gather = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
        let copied = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let host = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.buffer)
            .size(self.size as u64);
        // The COPY execution dependency keeps later writes to any alias of a
        // sampled range behind the read. It also orders the readiness marker.
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[gather]),
            );
            for (sample, src) in samples.iter().zip(buffers.iter().copied().flatten()) {
                device.cmd_copy_buffer(
                    cmd,
                    src.buffer,
                    self.buffer,
                    &[vk::BufferCopy::default()
                        .src_offset(src.offset)
                        .dst_offset(sample.offset as u64)
                        .size(src.len)],
                );
            }
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[copied]),
            );
            device.cmd_fill_buffer(
                cmd,
                self.buffer,
                (self.payload + 4 * index) as u64,
                4,
                READY,
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&[host]),
            );
        }
    }
}

fn ready(bytes: &[u8], payload: usize, index: usize) -> bool {
    let begin = payload + index * 4;
    bytes.get(begin..begin + 4) == Some(READY.to_le_bytes().as_slice())
}

impl Drop for Readback {
    fn drop(&mut self) {
        let device = &ctx().device;
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_counter_regions_and_markers_are_disjoint_and_exact() {
        let mut end = 0;
        let mut count = 0;
        for checkpoint in &CHECKPOINTS {
            assert!(checkpoint.samples.len() <= 3);
            for sample in checkpoint.samples {
                assert_eq!(sample.offset, end);
                assert_eq!((sample.guest.base | sample.guest.len) & 3, 0);
                end += sample.guest.len as usize;
                count += 1;
            }
        }
        assert_eq!((count, end), (7, PAYLOAD));
        let mut bytes = [0; READBACK_BYTES];
        for i in 0..CHECKPOINTS.len() {
            assert!(!ready(&bytes, PAYLOAD, i));
            let begin = PAYLOAD + 4 * i;
            bytes[begin..begin + 4].copy_from_slice(&READY.to_le_bytes());
            assert!(ready(&bytes, PAYLOAD, i));
            assert!(!ready(&bytes[..begin + 3], PAYLOAD, i));
        }
        assert!(trace_id(&[], TRACE_RECORDS, TRACE_BYTES).is_none());
    }

    #[test]
    fn instance_counter_requires_clean_selected_commands_and_both_draws() {
        let at = DISPATCHES[0];
        assert_eq!(command_index(&DISPATCHES, At { queue: 72, ..at }), None);
        assert!(healthy(Verdict::Done, false).is_ok());
        assert_eq!(healthy(Verdict::Done, true), Err("command_tainted"));
        assert_eq!(healthy(Verdict::Skip("refusal"), false), Err("refusal"));
        assert_eq!(
            coverage(None, 2, 0, &[]),
            Err((DISPATCHES[2], "missing_dispatch"))
        );
        assert_eq!(coverage(None, 3, 1, &[]), Err((DRAWS[1], "missing_draw")));
        assert_eq!(coverage(Some((at, "gap")), 3, 2, &[]), Err((at, "gap")));
        let mut hole = Hole::new("resolver_refusal", 1);
        hole.at = Some(At {
            queue: 72,
            submit: 0,
            packet: 1,
            ..at
        });
        assert!(coverage(None, 3, 2, std::slice::from_ref(&hole)).is_ok());
        hole.at.as_mut().unwrap().queue = at.queue;
        assert_eq!(
            coverage(None, 3, 2, &[hole]),
            Err((
                At {
                    submit: 0,
                    packet: 1,
                    ..at
                },
                "command_fenced_hole"
            ))
        );
        assert_eq!(
            coverage(None, 3, 2, &[Hole::new(ring::RING_OVERFLOW, 2)]),
            Err((at, "ring_overflow"))
        );
    }
}
