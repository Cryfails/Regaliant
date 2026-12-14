//! The word-map kernel on the device (covdbz4): dwords of a device buffer mapped to dwords of another by `rdna::kernels::word_map`, by buffer
//! device address, with no descriptor and no CPU read. Three uses, one pipeline:
//! - `HtileRate`: the HTILE shading rate of a depth surface (`gpudetile`'s gather puts the HTILE dwords in tight rows, this kernel makes the
//!   attachment texels of them), so the rate attachment of a pass is built on the device from the guest's own HTILE bytes (never read by the CPU).
//! - `F32ToD24` and `D24ToF32`: a 24-bit unorm depth held in a float (`depth_formats`) to the guest's word and back, for the guest sync and the
//!   first contents of a depth image over memory the GPU wrote.
//! - `U16ToF32`, `F32ToU16`, `U16ToD24` and `D24ToU16` (covdbz5): a 16-bit unorm guest depth, two to a dword in the guest and one a dword held, held as
//!   a float or as a 24-bit unorm. The source and the output are different parts of the staging (`depth_formats::guest_offset`).
//!
//! Cost: one dispatch per job, about the output's bytes written and the input's read once, and two global barriers around the dispatches of a call,
//! as `gpudetile::record`. The pipeline is made once.

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk::ctx;
use ash::vk;
use std::sync::OnceLock;

/// What a job does with its dwords (the kernel's `MODE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Four HTILE dwords to the four attachment texels of a dword (`aux`: the tile count).
    HtileRate,
    /// Four HTILE dwords of the 2 bit VRS encoding (x rate bit 10, y rate bit 11) to the four attachment texels of a dword (`aux`: the tile count).
    HtileRate2Bit,
    /// A float depth dword to the 24-bit unorm word of the guest.
    F32ToD24,
    /// A guest 24-bit unorm word to the float depth dword.
    D24ToF32,
    /// Each 16-bit guest word (two to a source dword) to the float depth dword (`count` outputs).
    U16ToF32,
    /// Two float depth dwords to the two 16-bit guest words of an output dword (`count` outputs, `aux` the float texels: the last dword of an odd count holds one).
    F32ToU16,
    /// Each 16-bit guest word to the 24-bit unorm held word.
    U16ToD24,
    /// Two held 24-bit unorm words to the two 16-bit guest words of an output dword (`aux` the held texels).
    D24ToU16,
}

impl Mode {
    pub fn code(self) -> u32 {
        match self {
            Mode::HtileRate => rdna::kernels::word_map::MODE_HTILE_RATE,
            Mode::HtileRate2Bit => rdna::kernels::word_map::MODE_HTILE_RATE_2BIT,
            Mode::F32ToD24 => rdna::kernels::word_map::MODE_F32_TO_D24,
            Mode::D24ToF32 => rdna::kernels::word_map::MODE_D24_TO_F32,
            Mode::U16ToF32 => rdna::kernels::word_map::MODE_U16_TO_F32,
            Mode::F32ToU16 => rdna::kernels::word_map::MODE_F32_TO_U16,
            Mode::U16ToD24 => rdna::kernels::word_map::MODE_U16_TO_D24,
            Mode::D24ToU16 => rdna::kernels::word_map::MODE_D24_TO_U16,
        }
    }
}

/// One dispatch: `count` output dwords at `dst` from the dwords at `src`.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub src: u64,
    pub dst: u64,
    pub count: u32,
    pub mode: Mode,
    pub aux: u32,
}

impl Job {
    /// The kernel's push constants.
    pub fn push_constants(&self) -> [u32; rdna::kernels::word_map::PC_WORDS] {
        [self.src as u32, (self.src >> 32) as u32, self.dst as u32, (self.dst >> 32) as u32, self.count, self.mode.code(), self.aux, 0]
    }
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

static PIPE: OnceLock<Result<Pipe, String>> = OnceLock::new();

fn build_pipe() -> Result<Pipe, String> {
    let c = ctx();
    if !c.device_addresses {
        return Err("no buffer device addresses".to_string());
    }
    unsafe {
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * rdna::kernels::word_map::PC_WORDS as u32 }];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("word map layout: {e}"))?;
        let code = rdna::kernels::word_map::word_map();
        let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("word map module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipeline = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec).map_err(|(_, e)| format!("word map pipeline: {e}"));
        c.device.destroy_shader_module(module, None);
        Ok(Pipe { pipeline: pipeline?[0], layout })
    }
}

fn pipe() -> Result<&'static Pipe, &'static str> {
    PIPE.get_or_init(build_pipe).as_ref().map_err(|e| {
        crate::warn!("native_frame: the word map kernel is unavailable: {e}");
        "word_map_unavailable"
    })
}

/// Whether the kernel can run (buffer device addresses and its pipeline).
pub fn available() -> bool {
    pipe().is_ok()
}

/// Records the dispatches of `jobs` into `cb`: one global barrier before (every earlier write is visible to the kernel), one dispatch each, one
/// barrier after (the kernel's writes are visible to the transfers and shaders that follow).
pub fn record(cb: vk::CommandBuffer, jobs: &[Job]) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Ok(());
    }
    let pipe = pipe()?;
    record_jobs(&ctx().device, cb, pipe, jobs);
    Ok(())
}

#[inline]
fn record_jobs(device: &ash::Device, cb: vk::CommandBuffer, pipe: &Pipe, jobs: &[Job]) {
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe {
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        for j in jobs {
            let bytes: Vec<u8> = j.push_constants().iter().flat_map(|w| w.to_le_bytes()).collect();
            device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            let groups = u64::from(j.count).div_ceil(u64::from(rdna::kernels::word_map::LOCAL_SIZE)).max(1);
            let gx = groups.min(65535) as u32;
            let gy = u64::from(j.count).div_ceil(u64::from(rdna::kernels::word_map::ROW)).max(1) as u32;
            device.cmd_dispatch(cb, gx, gy, 1);
        }
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
}

#[cfg(test)]
mod tests {
    use super::super::gpudetile::command_fixture::{Command, after_game_push, compute_push};
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn dq_word_map_pushes_every_mode_and_destination_after_its_pipeline_bind() {
        let pipe = Pipe { pipeline: vk::Pipeline::from_raw(10), layout: vk::PipelineLayout::from_raw(11) };
        let modes = [Mode::HtileRate, Mode::F32ToD24, Mode::D24ToF32, Mode::U16ToF32, Mode::F32ToU16, Mode::U16ToD24, Mode::D24ToU16, Mode::HtileRate2Bit];
        let mut jobs = modes.map(|mode| Job { src: 0x1_0000_0020, dst: 0x2_0000_0040, count: 65, mode, aux: 9 });
        let mut expected = vec![Command::Barrier, Command::Bind(vk::PipelineBindPoint::COMPUTE, pipe.pipeline)];
        for (code, job) in jobs.iter_mut().enumerate() {
            let delta = code as u32 * 0x1000;
            job.dst += u64::from(delta);
            expected.push(compute_push(pipe.layout, &[0x20, 1, 0x40 + delta, 2, 65, code as u32, 9, 0]));
            expected.push(Command::Dispatch([2, 1, 1]));
        }
        expected.push(Command::Barrier);
        assert_eq!(after_game_push(|device, cb| record_jobs(device, cb, &pipe, &jobs)), expected);
        assert!(after_game_push(|_, cb| record(cb, &[]).unwrap()).is_empty());
    }

    #[test]
    fn covdbz4_the_word_map_push_constants_are_the_jobs() {
        let j = Job { src: 0x1_2345_6780, dst: 0x2_0000_0010, count: 77, mode: Mode::D24ToF32, aux: 9 };
        assert_eq!(j.push_constants(), [0x2345_6780, 1, 0x10, 2, 77, 2, 9, 0]);
        assert_eq!(Job { mode: Mode::HtileRate, ..j }.push_constants()[5], 0);
        assert_eq!(Job { mode: Mode::HtileRate2Bit, ..j }.push_constants()[5], 7);
        assert_eq!(Job { mode: Mode::F32ToD24, ..j }.push_constants()[5], 1);
        for (mode, code) in [(Mode::U16ToF32, 3), (Mode::F32ToU16, 4), (Mode::U16ToD24, 5), (Mode::D24ToU16, 6)] {
            assert_eq!(Job { mode, ..j }.push_constants()[5], code);
        }
        assert_eq!(rdna::kernels::word_map::PC_WORDS, 8);
    }
}
