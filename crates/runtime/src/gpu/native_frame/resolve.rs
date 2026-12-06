//! The GPU descriptor check (GPU-data plan, step 7): a descriptor a shader of the frame wrote is decoded by the CPU from the
//! words the save holds there (the hint), and the device compares those words with the ones it holds, before the command
//! that reads them. Equal: the CPU's decode (and every proof made of it) is the device's. Different: a HOLE in the refusal
//! ring (`desc_gpu_changed_*`, with the first difference), and the command's block words that stand on the descriptor are
//! zeroed where the command has a slot for that (a bindless index of 0 is the null slot, a range of 0 reads nothing).
//!
//! One engine kernel (`rdna::kernels::desc_check`, never in the store), one invocation per job, no descriptors: its jobs
//! and checks are copied into this lane's own buffer with `vkCmdUpdateBuffer` and read through device addresses.
//!
//! Vulkan rules this relies on, from the Vulkan specification: a dispatch is recorded outside a rendering instance
//! (the draw lane ends its group first, as `close` does for dispatches); `vkCmdUpdateBuffer` needs `TRANSFER_DST` usage, a
//! 4-byte aligned offset and size of at most 65536 bytes; a write is visible to a later read only through a memory
//! dependency (the global barriers below, `src` the writer's stage and access, `dst` the reader's).

use super::ring::{CODE_DESC_GPU_CHANGED_BUFFER, CODE_DESC_GPU_CHANGED_IMAGE, CODE_DESC_GPU_CHANGED_SAMPLER, CODE_DESC_GPU_CHANGED_TABLE, CODE_DESC_GPU_CHANGED_LOAD};
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk::ctx;
use ash::vk;
use std::sync::OnceLock;

pub mod refusal {
    /// The check kernel's pipeline could not be made, or the device has no buffer addresses.
    pub const RESOLVER_UNAVAILABLE: &str = "desc_gpu_resolver_unavailable";
    /// The frame's jobs outgrew the lane's buffer.
    pub const RESOLVER_FULL: &str = "desc_gpu_resolver_full";
    /// A GPU-written descriptor word whose hint the save does not prove (a save hole names it), or a command that has no
    /// refusal ring to name a difference in.
    pub const NO_HINT: &str = "desc_gpu_written_no_hint";
    /// More words stand on one GPU-written descriptor than a job holds.
    pub const TOO_MANY_WORDS: &str = "desc_gpu_written_too_many_words";
}

/// Bytes of a lane's job buffer: a frame's jobs and checks are copied into it in order (a heavy frame's draws each re-run their
/// scalar loads, 32 bytes a word; 4 MiB ran out in the 1-1 save's frame).
const BUFFER_BYTES: u64 = 32 << 20;
/// The most checks one resource's job holds (a table of 64 entries of 8 words, and the pointers it stands on).
pub const MAX_CHECKS: usize = 640;
/// The most jobs of one command (every resource, and the scalar loads).
pub const MAX_JOBS: usize = 64;
/// A key of the pipeline cache file of the engine's own kernels ('i').
const PIPELINE_KEY: u64 = 0x47_44_37_01;

/// What a job is about; it names the ring entry (`desc_gpu_changed_<kind>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Buffer,
    Image,
    Sampler,
    Table,
    /// A scalar load the CPU copied into the command's SGPR block.
    Load,
}

impl Kind {
    pub fn code(self) -> u32 {
        match self {
            Kind::Buffer => CODE_DESC_GPU_CHANGED_BUFFER,
            Kind::Image => CODE_DESC_GPU_CHANGED_IMAGE,
            Kind::Sampler => CODE_DESC_GPU_CHANGED_SAMPLER,
            Kind::Table => CODE_DESC_GPU_CHANGED_TABLE,
            Kind::Load => CODE_DESC_GPU_CHANGED_LOAD,
        }
    }
}

/// One GPU-written word a decode stood on: its guest address and the value the CPU decoded with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Word {
    pub addr: u64,
    pub hint: u32,
}

/// One GPU-written word a job checks: its guest address and the hint, and where the device holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check {
    pub word: Word,
    pub buffer: vk::Buffer,
    pub offset: u64,
    /// A scalar load's data word: the device copies the word it holds to this dword of the command's SGPR block (the shader
    /// reads the device's word, nothing is decoded from it). None: the word is compared with its hint.
    pub copy_to: Option<u32>,
}

/// What a decode stood on that a shader of the frame wrote, before it is placed on the device: the words (with, for a scalar
/// load's data word, the dword of the command's SGPR block the device copies it to) and what to zero when one differs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    pub kind: Kind,
    /// The plan's resource the words belong to (none: a scalar load).
    pub res: Option<usize>,
    pub words: Vec<(Word, Option<u32>)>,
    /// Dwords of the command's SGPR block to zero when a compared word differs: (first dword, count).
    pub patch: Option<(u32, u32)>,
}

/// The words one resource (or load) of a command stands on, placed on the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub kind: Kind,
    pub checks: Vec<Check>,
    /// Dwords of the command's SGPR block to zero when a compared word differs: (first dword, count).
    pub patch: Option<(u32, u32)>,
    /// The command's SGPR block (buffer, byte offset): what `patch` and the copies of the checks are dwords of. Set once
    /// the block has a place.
    pub block: (vk::Buffer, u64),
}

impl Job {
    /// The job for `words`, each placed on the device through the arena.
    pub fn place(arena: &dyn super::issue::seam::Arena, kind: Kind, words: &[Word], patch: Option<(u32, u32)>) -> Result<Job, &'static str> {
        let words: Vec<(Word, Option<u32>)> = words.iter().map(|w| (*w, None)).collect();
        Job::place_copying(arena, kind, &words, patch)
    }

    /// As [`Job::place`], a word with a destination is copied there instead of compared.
    pub fn place_copying(arena: &dyn super::issue::seam::Arena, kind: Kind, words: &[(Word, Option<u32>)], patch: Option<(u32, u32)>) -> Result<Job, &'static str> {
        if words.len() > MAX_CHECKS {
            return Err(refusal::TOO_MANY_WORDS);
        }
        let mut checks = Vec::with_capacity(words.len());
        for (w, copy_to) in words {
            let b = arena.locate(super::compute::GuestRange { base: w.addr, len: 4 })?;
            checks.push(Check { word: *w, buffer: b.buffer, offset: b.offset, copy_to: *copy_to });
        }
        Ok(Job { kind, checks, patch, block: (vk::Buffer::null(), 0) })
    }

    /// The job for a [`Want`].
    pub fn of(arena: &dyn super::issue::seam::Arena, w: &Want) -> Result<Job, &'static str> {
        Job::place_copying(arena, w.kind, &w.words, w.patch)
    }

    /// The device words this job reads, as runs `(buffer, offset, length)` to declare read to the recorder.
    pub fn reads(&self) -> impl Iterator<Item = super::issue::seam::BufRef> + '_ {
        self.checks.iter().map(|c| super::issue::seam::BufRef { buffer: c.buffer, offset: c.offset, len: 4 })
    }
}

/// A job on the device: checks as device addresses, a patch as one device address and a count.
pub struct DeviceJob {
    pub kind: Kind,
    /// The guest address of the first word (the ring entry's address).
    pub addr: u64,
    /// (device address of the word, its hint, the device address to copy it to).
    pub checks: Vec<(u64, u32, Option<u64>)>,
    pub patch: Option<(u64, u32)>,
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

fn pipe() -> Result<&'static Pipe, &'static str> {
    static PIPE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    PIPE.get_or_init(|| {
        let c = ctx();
        if !c.device_addresses {
            return Err("no buffer device addresses".to_string());
        }
        unsafe {
            let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 28 }];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).map_err(|e| format!("desc check layout: {e}"))?;
            let code = rdna::kernels::desc_check();
            let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("desc check module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let pipeline = crate::gpu::pcache::with_cache('i', PIPELINE_KEY, |cache| c.device.work_compute_pipelines(cache, &[ci], None, Site::Exec)).map_err(|(_, e)| format!("desc check pipeline: {e}"));
            c.device.destroy_shader_module(module, None);
            Ok(Pipe { pipeline: pipeline?[0], layout })
        }
    })
    .as_ref()
    .map_err(|e| {
        crate::warn!("native_frame: the descriptor check kernel is unavailable: {e}");
        refusal::RESOLVER_UNAVAILABLE
    })
}

/// Whether the check kernel can run on this device (buffer addresses and its pipeline).
pub fn available() -> bool {
    pipe().is_ok()
}

/// The words of the job and check records the kernel reads: jobs first, then every job's checks.
pub fn records(jobs: &[DeviceJob]) -> Vec<u32> {
    let (jd, cd) = (rdna::kernels::desc_check_job_dwords() as usize, rdna::kernels::desc_check_check_dwords() as usize);
    let mut out = Vec::with_capacity(jd * jobs.len() + cd * jobs.iter().map(|j| j.checks.len()).sum::<usize>());
    let mut first = 0u32;
    for j in jobs {
        let (plo, phi, pn) = match j.patch {
            Some((a, n)) => (a as u32, (a >> 32) as u32, n),
            None => (0, 0, 0),
        };
        out.extend_from_slice(&[first, j.checks.len() as u32, plo, phi, pn, j.kind.code(), j.addr as u32, (j.addr >> 32) as u32]);
        first += j.checks.len() as u32;
    }
    for j in jobs {
        for &(dev, expect, copy) in &j.checks {
            let (mode, dlo, dhi) = match copy {
                Some(d) => (1, d as u32, (d >> 32) as u32),
                None => (0, 0, 0),
            };
            out.extend_from_slice(&[dev as u32, (dev >> 32) as u32, expect, mode, dlo, dhi, 0, 0]);
        }
    }
    out
}

/// One lane's recorder of descriptor checks: its own buffer (made at the first use) and a position in it that starts over
/// with each frame.
#[derive(Default)]
pub struct Resolver {
    buffer: Option<(vk::Buffer, vk::DeviceMemory, u64)>,
    at: u64,
}

impl Resolver {
    pub fn new() -> Resolver {
        Resolver::default()
    }

    /// A new frame: the earlier one is complete, the buffer starts over.
    pub fn reset(&mut self) {
        self.at = 0;
    }

    fn buffer(&mut self) -> Result<(vk::Buffer, u64), &'static str> {
        if let Some((b, _, a)) = self.buffer {
            return Ok((b, a));
        }
        let c = ctx();
        let (b, m, a) = c.device_buffer_addressed(BUFFER_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).map_err(|_| refusal::RESOLVER_FULL)?;
        if a == 0 {
            unsafe {
                c.device.destroy_buffer(b, None);
                c.device.free_memory(m, None);
            }
            return Err(refusal::RESOLVER_UNAVAILABLE);
        }
        self.buffer = Some((b, m, a));
        Ok((b, a))
    }

    /// Records the check of `jobs` before the command at `seq` on `queue`: the records copied in, the kernel dispatched, the
    /// writes made visible to the command's own reads. Outside a rendering instance. The memory the checks read was declared
    /// read through the recorder first (it owes the barrier from the writers of the words); `ring` is the refusal ring's
    /// device address.
    pub fn record(&mut self, cb: vk::CommandBuffer, jobs: &[Job], seq: u32, queue: u32, ring: u64) -> Result<(), &'static str> {
        if jobs.is_empty() {
            return Ok(());
        }
        if ring == 0 {
            return Err(refusal::NO_HINT);
        }
        let pipe = pipe()?;
        let c = ctx();
        let device: Vec<DeviceJob> = jobs
            .iter()
            .map(|j| {
                let block_addr = if j.patch.is_some() || j.checks.iter().any(|k| k.copy_to.is_some()) { c.buffer_address(j.block.0) + j.block.1 } else { 0 };
                DeviceJob {
                kind: j.kind,
                addr: j.checks.first().map_or(0, |c| c.word.addr),
                checks: j.checks.iter().map(|k| (c.buffer_address(k.buffer) + k.offset, k.word.hint, k.copy_to.map(|d| block_addr + 4 * u64::from(d)))).collect(),
                patch: j.patch.map(|(first, n)| (block_addr + 4 * u64::from(first), n)),
                }
            })
            .collect();
        let words = records(&device);
        let bytes = words.len() as u64 * 4;
        let (buffer, base) = self.buffer()?;
        let at = self.at.next_multiple_of(16);
        if at + bytes > BUFFER_BYTES {
            return Err(refusal::RESOLVER_FULL);
        }
        let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let jobs_addr = base + at;
        let mut pc = [0u8; 28];
        for (k, v) in [jobs_addr as u32, (jobs_addr >> 32) as u32, jobs.len() as u32, ring as u32, (ring >> 32) as u32, seq, queue].into_iter().enumerate() {
            pc[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        let groups = (jobs.len() as u32).div_ceil(rdna::kernels::desc_check_local_size());
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::UNIFORM_READ | vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_READ)];
        unsafe {
            for (k, chunk) in data.chunks(65536).enumerate() {
                c.device.cmd_update_buffer(cb, buffer, at + 65536 * k as u64, chunk);
            }
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            c.device.cmd_dispatch(cb, groups, 1, 1);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
        }
        self.at = at + bytes;
        Ok(())
    }
}

impl Drop for Resolver {
    fn drop(&mut self) {
        if let Some((b, m, _)) = self.buffer.take() {
            let c = ctx();
            unsafe {
                c.device.destroy_buffer(b, None);
                c.device.free_memory(m, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::issue::seam::Recorder;

    #[test]
    fn records_are_jobs_first_then_each_jobs_checks() {
        let jobs = [
            DeviceJob { kind: Kind::Image, addr: 0x1_0000_1000, checks: vec![(0x2_0000_0010, 7, None), (0x2_0000_0014, 8, Some(0x3_0000_0040))], patch: Some((0x3_0000_0020, 1)) },
            DeviceJob { kind: Kind::Buffer, addr: 0x40, checks: vec![(0x2_0000_0030, 9, None)], patch: None },
        ];
        let r = records(&jobs);
        assert_eq!(r.len(), 8 * 2 + 8 * 3);
        assert_eq!(&r[0..8], &[0, 2, 0x20, 3, 1, CODE_DESC_GPU_CHANGED_IMAGE, 0x1000, 1]);
        assert_eq!(&r[8..16], &[2, 1, 0, 0, 0, CODE_DESC_GPU_CHANGED_BUFFER, 0x40, 0]);
        assert_eq!(&r[16..24], &[0x10, 2, 7, 0, 0, 0, 0, 0]);
        assert_eq!(&r[24..32], &[0x14, 2, 8, 1, 0x40, 3, 0, 0], "a copy names its destination");
        assert_eq!(&r[32..40], &[0x30, 2, 9, 0, 0, 0, 0, 0]);
    }

    /// Needs a device: `cargo test ... the_check_on_the_device -- --ignored`. Equal words change nothing; a word that differs
    /// is a hole in the ring (actual and expected) and zeroes the job's patch; a copy puts the device's word in the block.
    #[test]
    #[ignore]
    fn the_check_on_the_device() {
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let c = ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let (words, _, wp) = c.host_buffer(64, usage).unwrap();
        let (block, _, bp) = c.host_buffer(64, usage).unwrap();
        let (wp, bp) = (wp.cast::<u32>(), bp.cast::<u32>());
        unsafe {
            for (i, v) in [10u32, 20, 30, 40].into_iter().enumerate() {
                wp.add(i).write(v);
            }
            for i in 0..16 {
                bp.add(i).write(0xAAAA);
            }
        }
        let at = |i: u64| (words, 4 * i);
        let chk = |i: u64, hint: u32, copy_to: Option<u32>| Check { word: Word { addr: 0x1000 + 4 * i, hint }, buffer: at(i).0, offset: at(i).1, copy_to };
        let jobs = [
            // Equal: nothing happens.
            Job { kind: Kind::Buffer, checks: vec![chk(0, 10, None)], patch: Some((0, 2)), block: (block, 0) },
            // Differs (20 against 99): a hole, and the patch dwords 2..4 are zeroed.
            Job { kind: Kind::Image, checks: vec![chk(1, 99, None)], patch: Some((2, 2)), block: (block, 0) },
            // A load: the device's word is copied to dword 6, which is no difference.
            Job { kind: Kind::Load, checks: vec![chk(2, 5, Some(6))], patch: None, block: (block, 0) },
        ];
        let cb = rec.cmd();
        let mut resolver = Resolver::new();
        resolver.record(cb, &jobs, 41, 3, rec.ring().address()).unwrap();
        rec.submit_wait().unwrap();
        let b: Vec<u32> = (0..8).map(|i| unsafe { bp.add(i).read() }).collect();
        assert_eq!(b, [0xAAAA, 0xAAAA, 0, 0, 0xAAAA, 0xAAAA, 30, 0xAAAA]);
        let h = rec.ring().holes_after_fence();
        assert_eq!(h.iter().map(|h| (h.name.as_str(), h.addr, h.detail)).collect::<Vec<_>>(), [("desc_gpu_changed_image", 0x1004, Some(20)), ("ring_taints_after:41", 0, None)]);
    }
}
