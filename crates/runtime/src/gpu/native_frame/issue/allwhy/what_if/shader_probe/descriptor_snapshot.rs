//! Snapshot descriptor words at their consumer, using the native resolver's
//! checked chain evaluator. Read the private result after the replay fence.

use super::{MAX_ALLOCATION, MAX_JOBS, ReplayResourceSpec, compute};
use crate::gpu::{
    native_frame::{
        compute::{CapturedImageWords, GuestRange, ReplayImageSources},
        hostlife::vk_lost,
        issue::{arena::DevRun, seam::Ctx},
        resolve::{self, Op, Src},
    },
    native_pass::direct::work::{DeviceWork, Site},
    spirv_code, vk as device,
};
use ash::vk;
use rdna::kernels;
use std::sync::{OnceLock, atomic::{AtomicBool, Ordering}};

use super::Buffer;

const HEADER_BYTES: u64 = 16;
const JOB_BYTES: u64 = kernels::RESOLVE_JOB_DWORDS as u64 * 4;
const WORD_RESULT_BYTES: u64 = 2 * 4;
const RESULT_BYTES: u64 = 8 * WORD_RESULT_BYTES;
const RUN_BYTES: u64 = kernels::RESOLVE_RUN_DWORDS as u64 * 4;
const RANGE_QUERIES: usize = 1024;
pub(super) const MAX_ROWS: u64 = (MAX_ALLOCATION - HEADER_BYTES) / (JOB_BYTES + RESULT_BYTES);
static UNCONFIRMED_SNAPSHOT: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
pub(super) struct Probe {
    buffer: Option<Buffer>,
    used: u64,
    pub(super) batches: usize,
    pub(super) rows: usize,
}

pub(super) enum Resource {
    Observed(ReplayResourceSpec),
    Device(Vec<Row>),
}

type Row = [Word; 8];

#[derive(Clone, Copy)]
pub(super) enum Word {
    Known(u32),
    Snapshot(u64),
    Unavailable(&'static str),
}

pub(super) fn has_chains(sources: &ReplayImageSources) -> bool {
    sources.iter().any(|src| matches!(src, Ok(Src::Chain(_))))
}

pub(super) fn cpu_words(sources: &ReplayImageSources, reason: &'static str) -> CapturedImageWords {
    sources.each_ref().map(|src| match src {
        Ok(Src::Known(value)) => Ok(*value),
        Ok(Src::Chain(_)) => Err(reason),
        Err(reason) => Err(*reason),
    })
}

impl Probe {
    pub(super) fn record(
        &mut self,
        cx: &Ctx<'_>,
        observed: &[ReplayResourceSpec],
    ) -> Result<Vec<Resource>, &'static str> {
        if UNCONFIRMED_SNAPSHOT.load(Ordering::Relaxed) {
            return Err("descriptor_snapshot_previous_fence_unconfirmed");
        }
        let cmd = cx
            .io
            .rec
            .what_if_transfer_cmd()
            .ok_or("descriptor_snapshot_recorder_unavailable")?;
        let count: u64 = observed
            .iter()
            .filter_map(|spec| match spec {
                ReplayResourceSpec::Device(rows) => Some(
                    rows.iter()
                        .filter(|row| has_chains(row))
                        .count() as u64,
                ),
                _ => None,
            })
            .sum();
        if self.batches >= MAX_JOBS || count == 0 || count > MAX_ROWS {
            return Err("descriptor_snapshot_frame_budget");
        }
        let all_runs = cx
            .io
            .arena
            .device_runs()
            .ok_or("descriptor_snapshot_run_table_unavailable")?;
        let mut sources = observed
            .iter()
            .filter_map(|spec| match spec {
                ReplayResourceSpec::Device(rows) => Some(rows),
                _ => None,
            })
            .flatten()
            .flatten()
            .filter_map(|source| source.as_ref().ok())
            .filter_map(|source| match source {
                Src::Chain(chain) => Some(chain),
                Src::Known(_) => None,
            });
        let start = self.used.next_multiple_of(16);
        let output = start + HEADER_BYTES + count * JOB_BYTES;
        let run_start = (output + count * RESULT_BYTES).next_multiple_of(16);
        let run_capacity = MAX_ALLOCATION.saturating_sub(run_start) / RUN_BYTES;
        if run_capacity == 0 {
            return Err("descriptor_snapshot_frame_budget");
        }
        let indirect = sources.clone().any(|chain| {
            !matches!(chain.ops.as_slice(), [Op::Deref32(_) | Op::AlignedDeref32(_)])
        });
        let runs = if indirect {
            proved_runs(&all_runs.runs, run_capacity as usize, |range| {
                readable(cx, range)
            })?
        } else {
            // A known direct address needs only its own word in the proof
            // table. A missing word refuses its row without discarding others.
            let mut direct = Vec::new();
            for chain in &mut sources {
                let (off, align) = match chain.ops.as_slice() {
                    [Op::Deref32(off)] => (*off, false),
                    [Op::AlignedDeref32(off)] => (*off, true),
                    _ => unreachable!("checked direct chain operations"),
                };
                let Some(addr) = chain.base.checked_add(u64::from(off)) else {
                    continue;
                };
                let base = if align { addr & !3 } else { addr };
                let range = GuestRange { base, len: 4 };
                if base % 4 == 0
                    && readable(cx, range)
                    && let Some((dev, _)) = resolve::find_run(&all_runs.runs, base, 4)
                {
                    direct.push(DevRun {
                        start: base,
                        end: base + 4,
                        dev,
                    });
                }
            }
            direct.sort_unstable_by_key(|r| r.start);
            direct.dedup();
            direct
        };
        if runs.len() as u64 > run_capacity {
            return Err("descriptor_snapshot_run_budget");
        }

        let c = device::try_ctx().ok_or("descriptor_snapshot_device_unavailable")?;
        let groups = (count as u32).div_ceil(kernels::RESOLVE_LOCAL_SIZE);
        check_offer(
            c.device_addresses,
            &device::float_facts(),
            &c.limits,
            groups,
        )?;
        let pipe = pipe(c)?;
        if self.buffer.is_none() {
            let usage =
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            self.buffer = Some(Buffer::private(MAX_ALLOCATION, usage, MAX_ALLOCATION)?);
        }
        let buffer = self.buffer.as_ref().unwrap();
        let base = c.buffer_address(buffer.handle());
        if base == 0 {
            return Err("descriptor_snapshot_address_unavailable");
        }
        let mut jobs = Vec::with_capacity((count * JOB_BYTES / 4) as usize);
        let mut next_output = output;
        let resources = observed
            .iter()
            .map(|spec| {
                let ReplayResourceSpec::Device(rows) = spec else {
                    return Ok(Resource::Observed(spec.clone()));
                };
                let rows = rows
                    .iter()
                    .map(|row| {
                        if !has_chains(row) {
                            return Ok(cpu_words(row, "descriptor_snapshot_not_evaluated")
                                .map(|word| word.map_or_else(Word::Unavailable, Word::Known)));
                        }
                        // The private entry point consumes only the encoded sources
                        // and destination. It never uses the image job's bind fields.
                        let slot = next_output;
                        let mut status = row.each_ref().map(|src| match src {
                            Ok(Src::Known(value)) => Word::Known(*value),
                            Ok(Src::Chain(_)) => Word::Snapshot(slot),
                            Err(reason) => Word::Unavailable(reason),
                        });
                        // Substitutes occupy private job slots only. Their
                        // returned bits can never replace a missing word.
                        let mut input = row.each_ref().map(|src| src.as_ref().ok().cloned().unwrap_or(Src::Known(0)));
                        let encode = |words| resolve::encode(&resolve::Job::image(words, 0, 0), base + slot, 0, 0);
                        let job = match encode(input.to_vec()) {
                            Ok(job) => job,
                            Err(_) => {
                                for (source, word) in input.iter_mut().zip(&mut status) {
                                    if matches!(word, Word::Snapshot(_))
                                        && let Err(reason) = encode(vec![source.clone()])
                                    {
                                        *word = Word::Unavailable(reason);
                                        *source = Src::Known(0);
                                    }
                                }
                                encode(input.to_vec())?
                            }
                        };
                        jobs.extend(job);
                        next_output += RESULT_BYTES;
                        Ok(std::array::from_fn(|i| match status[i] {
                            Word::Snapshot(slot) => Word::Snapshot(slot + i as u64 * WORD_RESULT_BYTES),
                            other => other,
                        }))
                    })
                    .collect::<Result<Vec<_>, &'static str>>()?;
                Ok(Resource::Device(rows))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let runs_words = resolve::run_records(&runs);
        let used = run_start + runs_words.len() as u64 * 4;
        debug_assert!(used <= MAX_ALLOCATION && next_output <= run_start);
        let write = |offset: u64, words: &[u32]| {
            // Distinct command slots. The private host-coherent allocation is
            // published at submit and never modified after the slot is recorded.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    buffer.mapped().add(offset as usize),
                    words.len() * 4,
                );
            }
        };
        write(start, &[groups, 1, 1, count as u32]);
        write(start + HEADER_BYTES, &jobs);
        write(run_start, &runs_words);
        let mut push = [0; kernels::RESOLVE_PC_DWORDS as usize];
        address(&mut push[0..2], base + start);
        address(&mut push[7..9], base + run_start);
        push[9] = runs.len() as u32;

        // Vulkan Synchronization and Cache Control: writes made available
        // to the host memory domain become visible via a host read access
        // scope. Also order earlier arena writes before the probe and its
        // reads before later arena writes (write-after-read execution dependency).
        let before = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ);
        let after = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST);
        let host = vk::BufferMemoryBarrier2::default()
            .buffer(buffer.handle())
            .offset(output)
            .size(count * RESULT_BYTES)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ);
        let bytes: Vec<_> = push.into_iter().flat_map(u32::to_le_bytes).collect();
        unsafe {
            c.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&[before]),
            );
            c.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            c.device
                .cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            c.device.cmd_dispatch(cmd, groups, 1, 1);
            c.device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .memory_barriers(&[after])
                    .buffer_memory_barriers(&[host]),
            );
        }
        self.used = used;
        self.batches += 1;
        self.rows += count as usize;
        Ok(resources)
    }

    pub(super) fn allocation(&self) -> u64 {
        self.buffer.as_ref().map_or(0, |b| b.allocation)
    }

    pub(super) fn retire(&mut self, fenced: bool) {
        if !fenced && self.batches != 0 && let Some(buffer) = self.buffer.take() {
            // A recorded command may still write this buffer. No later
            // probe can allocate a second uncertain buffer in this process.
            UNCONFIRMED_SNAPSHOT.store(true, Ordering::Relaxed);
            std::mem::forget(buffer);
        }
    }

    pub(super) fn words(&self, fenced: bool, row: Row) -> CapturedImageWords {
        row.map(|word| match word {
            Word::Known(value) => Ok(value),
            Word::Unavailable(reason) => Err(reason),
            Word::Snapshot(_) if !fenced => Err("descriptor_snapshot_fence_unobserved"),
            Word::Snapshot(slot) => {
                let buffer = self
                    .buffer
                    .as_ref()
                    .ok_or("descriptor_snapshot_result_unavailable")?;
                // Host-coherent slot owned by this probe. The replay fence
                // and the shader-to-host dependency have both completed.
                let pair = unsafe {
                    buffer.mapped().add(slot as usize).cast::<[u32; 2]>().read()
                };
                completed(pair)
            }
        })
    }
}

fn completed([status, value]: [u32; 2]) -> Result<u32, &'static str> {
    match status {
        1 => Ok(value),
        0 => Err("descriptor_snapshot_completion_missing"),
        n if n == kernels::CODE_POINTER_HIGH_BITS => Err(compute::refusal::POINTER_HIGH_BITS),
        _ => Err("descriptor_snapshot_chain_source_unproved"),
    }
}

fn readable(cx: &Ctx<'_>, range: GuestRange) -> bool {
    let arena = cx.io.arena;
    if arena.gpu_image_dirty(range)
        || cx.images.guest_sync_owed(arena, range)
        || arena.non_resident(range)
    {
        return false;
    }
    if arena.save_hole(range).is_none() && cx.unrun.book().is_none_or(|book| !book.covers(range)) {
        return true;
    }
    // A skipped writer does not supply data. An independently recorded
    // whole-range GPU write can supply the observed replay value, under
    // the replay-buffer premise even if other writes were skipped.
    let end = range.base + range.len;
    arena.gpu_written(range) && arena.gpu_written_pieces(range).as_slice() == [(range.base, end)]
}

fn proved_runs(
    all: &[DevRun],
    capacity: usize,
    mut readable: impl FnMut(GuestRange) -> bool,
) -> Result<Vec<DevRun>, &'static str> {
    let mut proved = Vec::new();
    let mut queries = RANGE_QUERIES;
    // Probe full runs first, then bisect ranges with an unproved writer or
    // unavailable save bytes. Prefer dword-pair boundaries, then try the
    // individual dwords. Adjacent proved spans in a run are coalesced so
    // the resolver can still require all eight bytes for a pointer read.
    for &run in all {
        let first = proved.len();
        let mut pending = vec![run];
        while let Some(run) = pending.pop() {
            if queries == 0 {
                return Err("descriptor_snapshot_run_proof_budget");
            }
            queries -= 1;
            if readable(GuestRange {
                base: run.start,
                len: run.end - run.start,
            }) {
                if proved.len() > first
                    && let Some(last) = proved.last_mut()
                    && extend_run(last, run)
                {
                    continue;
                }
                if proved.len() == capacity {
                    return Err("descriptor_snapshot_run_budget");
                }
                proved.push(run);
                continue;
            }
            let center = run.start + (run.end - run.start) / 2;
            let pair = center & !7;
            let middle = if pair > run.start && pair < run.end { pair } else { center & !3 };
            if middle > run.start && middle < run.end {
                pending.push(DevRun {
                    start: middle,
                    dev: run.dev + middle - run.start,
                    ..run
                });
                pending.push(DevRun { end: middle, ..run });
            }
        }
    }
    Ok(proved)
}

fn extend_run(first: &mut DevRun, second: DevRun) -> bool {
    if first.end == second.start
        && first.dev.checked_add(first.end - first.start) == Some(second.dev)
    {
        first.end = second.end;
        true
    } else {
        false
    }
}

fn address(words: &mut [u32], value: u64) {
    words[0] = value as u32;
    words[1] = (value >> 32) as u32;
}

fn check_offer(
    addresses: bool,
    features: &spirv_code::FloatFacts,
    limits: &vk::PhysicalDeviceLimits,
    groups: u32,
) -> Result<(), &'static str> {
    // Vulkan SPIR-V Environment and RuntimeSpirv-x-06432, plus the compute
    // limits used by the existing resolver (one fixed workgroup width).
    if !addresses
        || features.shader & spirv_code::FloatFacts::INT64 == 0
        || limits.max_push_constants_size < kernels::RESOLVE_PC_DWORDS * 4
        || limits.max_compute_work_group_invocations < kernels::RESOLVE_LOCAL_SIZE
        || limits.max_compute_work_group_size[0] < kernels::RESOLVE_LOCAL_SIZE
        || limits.max_compute_work_group_count[0] < groups
    {
        return Err("descriptor_snapshot_compute_offer_unavailable");
    }
    Ok(())
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

fn pipe(c: &device::Ctx) -> Result<&'static Pipe, &'static str> {
    static PIPE: OnceLock<Result<Pipe, &'static str>> = OnceLock::new();
    PIPE.get_or_init(|| {
        let properties = unsafe {
            c.instance
                .get_physical_device_queue_family_properties(c.pdev)
        };
        if !properties[c.queue_family as usize]
            .queue_flags
            .contains(vk::QueueFlags::COMPUTE)
        {
            return Err("descriptor_snapshot_queue_has_no_compute");
        }
        let code = kernels::desc_resolve_probe();
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(kernels::RESOLVE_PC_DWORDS * 4);
        let d = &c.device;
        unsafe {
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&[range]),
                    None,
                )
                .map_err(vk_lost("vkCreatePipelineLayout"))
                .map_err(|_| "descriptor_snapshot_layout_failed")?;
            let result = (|| {
                let module = d
                    .work_shader_module(
                        &vk::ShaderModuleCreateInfo::default().code(&code),
                        None,
                        Site::Exec,
                    )
                    .map_err(|_| "descriptor_snapshot_module_failed")?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let info = vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout);
                let made =
                    d.work_compute_pipelines(vk::PipelineCache::null(), &[info], None, Site::Exec);
                d.destroy_shader_module(module, None);
                match made {
                    Ok(pipelines) => Ok(Pipe {
                        pipeline: pipelines[0],
                        layout,
                    }),
                    Err((pipelines, _)) => {
                        for pipeline in pipelines.into_iter().filter(|&p| p != vk::Pipeline::null())
                        {
                            d.destroy_pipeline(pipeline, None);
                        }
                        Err("descriptor_snapshot_pipeline_failed")
                    }
                }
            })();
            if result.is_err() {
                d.destroy_pipeline_layout(layout, None);
            }
            result
        }
    })
    .as_ref()
    .map_err(|reason| *reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_snapshot_checks_completion_and_preserves_zero_words() {
        assert_eq!(
            completed([0, 9]),
            Err("descriptor_snapshot_completion_missing")
        );
        assert_eq!(
            completed([kernels::CODE_POINTER_HIGH_BITS, 9]),
            Err(compute::refusal::POINTER_HIGH_BITS)
        );
        assert_eq!(
            completed([rdna::translate::ring::CODE_DESC_GPU_UNMAPPED, 9]),
            Err("descriptor_snapshot_chain_source_unproved")
        );
        assert_eq!(completed([1, 0]), Ok(0));
        assert_eq!(completed([1, 0xc001_d00d]), Ok(0xc001_d00d));
        let mut row = [Word::Known(0xc001_d00d); 8];
        row[0] = Word::Snapshot(0);
        let mut expected = [Ok(0xc001_d00d); 8];
        expected[0] = Err("descriptor_snapshot_fence_unobserved");
        assert_eq!(
            Probe::default().words(false, row),
            expected
        );
    }

    #[test]
    fn descriptor_snapshot_checks_only_the_required_device_offer() {
        let features = spirv_code::FloatFacts {
            shader: spirv_code::FloatFacts::INT64,
            ..spirv_code::FloatFacts::NONE
        };
        let limits = vk::PhysicalDeviceLimits {
            max_push_constants_size: kernels::RESOLVE_PC_DWORDS * 4,
            max_compute_work_group_invocations: kernels::RESOLVE_LOCAL_SIZE,
            max_compute_work_group_size: [kernels::RESOLVE_LOCAL_SIZE, 1, 1],
            max_compute_work_group_count: [3, 1, 1],
            ..Default::default()
        };
        let missing = Err("descriptor_snapshot_compute_offer_unavailable");
        assert_eq!(check_offer(true, &features, &limits, 3), Ok(()));
        assert_eq!(check_offer(false, &features, &limits, 3), missing);
        assert_eq!(
            check_offer(true, &spirv_code::FloatFacts::NONE, &limits, 3),
            missing
        );
        assert_eq!(check_offer(true, &features, &limits, 4), missing);
        for reject in [
            |l: &mut vk::PhysicalDeviceLimits| l.max_push_constants_size -= 1,
            |l: &mut vk::PhysicalDeviceLimits| l.max_compute_work_group_invocations -= 1,
            |l: &mut vk::PhysicalDeviceLimits| l.max_compute_work_group_size[0] -= 1,
        ] {
            let mut restricted = limits;
            reject(&mut restricted);
            assert_eq!(check_offer(true, &features, &restricted, 3), missing);
        }
    }

    #[test]
    fn descriptor_snapshot_reads_direct_and_chained_gpu_words_in_command_order() {
        use crate::gpu::native_frame::issue::{
            arena::{DeviceRuns, Written},
            barrier::VkRecorder,
            seam::{
                Arena, BufRef, Io, Recorder, Unrun,
                fakes::{HoleList, NoImages, NoShaders},
            },
        };
        use std::sync::Arc;

        struct TestArena(DeviceRuns, Option<u64>);
        impl Arena for TestArena {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> {
                Err("fixture_uses_device_addresses")
            }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
                Err("fixture_has_no_cpu_descriptor")
            }
            fn save_hole(&self, range: GuestRange) -> Option<&str> {
                self.1.filter(|&hole| range.base < hole + 4 && hole < range.base + range.len)
                    .map(|_| "fixture_unread_word")
            }
            fn device_runs(&self) -> Option<DeviceRuns> {
                Some(self.0.clone())
            }
        }

        let _lock = crate::gpu::native_frame::bindless::one_stream();
        if device::init().is_err() {
            eprintln!("descriptor GPU witness unavailable: Vulkan initialization");
            return;
        }
        let c = device::ctx();
        if check_offer(c.device_addresses, &device::float_facts(), &c.limits, 1).is_err() {
            eprintln!("descriptor GPU witness unavailable: device offer");
            return;
        }
        let mut probe = Probe::default();
        let usage =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        probe.buffer = match Buffer::private(MAX_ALLOCATION, usage, MAX_ALLOCATION) {
            Ok(buffer) => Some(buffer),
            Err(reason) => {
                eprintln!("descriptor GPU witness unavailable: {reason}");
                return;
            }
        };
        let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let (buffer, memory, dev) = c.device_buffer_addressed(64, usage).unwrap();
        let base = 0x1000;
        let runs = DeviceRuns {
            version: 1,
            runs: Arc::new(vec![DevRun {
                start: base,
                end: base + 64,
                dev,
            }]),
        };
        let arena = TestArena(runs.clone(), None);
        let partial = TestArena(runs, Some(base + 20));
        let ptr = BufRef {
            buffer,
            offset: 0,
            len: 8,
        };
        let t = BufRef {
            buffer,
            offset: 16,
            len: 32,
        };
        let first = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        let second = [0x1000, 57 << 20, 0, 10 << 28, 1, 0, 1, 0];
        rec.cp_write(ptr, &[(base + t.offset) as u32, 0]).unwrap();
        let mut observe = |rec: &mut VkRecorder, arena: &TestArena, chained| {
            let row = std::array::from_fn(|i| {
                let (base, ops) = if chained {
                    (base, vec![Op::Deref64(0), Op::AlignedDeref32(4 * i as u32)])
                } else {
                    (base + t.offset, vec![Op::Deref32(4 * i as u32)])
                };
                Ok(Src::Chain(resolve::Chain { base, ops }))
            });
            let mut holes = HoleList::default();
            let mut images = NoImages;
            let mut unrun = Unrun::default();
            let cx = Ctx::replay(
                Io {
                    arena,
                    rec,
                    holes: &mut holes,
                },
                &mut images,
                &NoShaders,
                &mut unrun,
            );
            let snapshot = probe
                .record(&cx, &[ReplayResourceSpec::Device(vec![row])])
                .unwrap();
            let Resource::Device(mut rows) = snapshot.into_iter().next().unwrap() else {
                panic!("expected snapshot");
            };
            rows.pop().unwrap()
        };
        rec.cp_write(t, &first).unwrap();
        let prior = observe(&mut rec, &arena, false);
        rec.cp_write(t, &second).unwrap();
        let current = observe(&mut rec, &arena, true);
        let partial_direct = observe(&mut rec, &partial, false);
        let partial_chained = observe(&mut rec, &partial, true);
        rec.cp_fill(t, u32::MAX).unwrap();
        rec.submit_wait().unwrap();
        assert_eq!(probe.words(true, prior), first.map(Ok));
        assert_eq!(probe.words(true, current), second.map(Ok));
        let mut expected = second.map(Ok);
        expected[1] = Err("descriptor_snapshot_chain_source_unproved");
        assert_eq!(probe.words(true, partial_direct), expected);
        assert_eq!(probe.words(true, partial_chained), expected);
        assert_eq!((probe.batches, probe.rows, rec.submits), (4, 4, 1));
        unsafe {
            c.device.destroy_buffer(buffer, None);
            c.device.free_memory(memory, None);
        }
    }

    #[test]
    fn descriptor_snapshot_run_table_excludes_a_hole_and_keeps_address_bias() {
        let all = [DevRun {
            start: 0x100,
            end: 0x140,
            dev: 0x200,
        }];
        let readable = |r: GuestRange| r.base + r.len <= 0x118 || r.base >= 0x120;
        let runs = proved_runs(&all, 8, readable).unwrap();
        assert_eq!(resolve::find_run(&runs, 0x118, 4), None);
        assert_eq!(resolve::find_run(&runs, 0x114, 4).unwrap().0, 0x214);
        assert_eq!(resolve::find_run(&runs, 0x120, 8).unwrap().0, 0x220);
        assert_eq!(
            proved_runs(&all, 1, readable),
            Err("descriptor_snapshot_run_budget")
        );
        assert_eq!(proved_runs(&all, 1, |_| true).unwrap(), all);
    }
}
