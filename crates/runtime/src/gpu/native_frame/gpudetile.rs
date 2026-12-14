//! First contents of an image made over memory the GPU wrote as a buffer, put in the image's order on the device.
//!
//! A shader of the frame that stores to a storage buffer writes the arena's device copy of guest memory; the CPU view of those bytes
//! is stale (`desc_gpu_written_load`). An image made over that memory (a `VkImage` in optimal tiling is its own allocation, and
//! Vulkan does not mirror a buffer write into it) takes its first texels from the device copy, in the same order the CPU detiler
//! gives them: one dispatch of `rdna::kernels::detile_native` per (mip, layer) reads the layer from the arena by buffer device
//! address and writes its tightly packed rows to a device staging buffer, which `vkCmdCopyBufferToImage` then copies with the regions
//! the CPU path uses. Bytes are moved, never converted, and nothing is read back to the CPU (Vulkan, "Copying Data Between Buffers and
//! Images": a buffer to image copy reads the buffer's texels as `bufferRowLength` and `bufferImageHeight` describe them).
//!
//! The address rule is the XOR-linear full-coordinate rule of `detile.rs` as data (`NativeLayout::device_words`): no tables to
//! upload, the push constants carry the pattern's masks. Cost per image made over written memory: one dispatch per (mip, layer) of the
//! view, about the image's bytes read and written once, two global barriers around the dispatches, and a device-local staging buffer
//! the size of the image's bytes (class size), taken from the staging list (`images/stagingpool.rs`: no Vulkan allocation when one of the class
//! is idle) and given back to it when the frame's fence has passed. An element of 4, 8 or 16 bytes is one invocation (its address is worked out
//! once for its dwords); on a 4090 at 3840 x 2160 RGBA16F the two kernels of a handoff take 0.35 ms (`the_handoff_stages_on_the_device`).

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk::ctx;
use ash::vk;
use std::sync::OnceLock;

/// Push-constant dwords of the kernel (`rdna::kernels::DETILE_NATIVE_PC_WORDS`, a `static` there).
const PC_WORDS: usize = 32;

/// One dispatch: the layer's device address (byte 0 of the layer), the output address, and the layout's words for the (mip, layer).
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub src: u64,
    pub dst: u64,
    pub words: [u32; 28],
}

impl Job {
    /// The kernel's push constants.
    pub fn push_constants(&self) -> [u32; PC_WORDS] {
        let mut pc = [0u32; PC_WORDS];
        pc[0] = self.src as u32;
        pc[1] = (self.src >> 32) as u32;
        pc[2] = self.dst as u32;
        pc[3] = (self.dst >> 32) as u32;
        pc[4..].copy_from_slice(&self.words);
        pc
    }

    /// Output dwords of the dispatch.
    pub fn count(&self) -> u32 {
        self.words[7]
    }

    /// Invocations of the dispatch: an element of 4, 8 or 16 bytes is one invocation (its 1, 2 or 4 dwords, the address worked out once), an
    /// element of 1 or 2 bytes shares its dword with others and is one invocation a dword (`rdna::kernels::detile_native`).
    pub fn invocations(&self) -> u32 {
        let elem_log2 = (self.words[6] >> 24) & 7;
        self.words[7].div_ceil(1 << elem_log2.saturating_sub(2))
    }
}

/// The output dwords of a (mip, layer) rounded up to the staging alignment (16 bytes): the bytes the staging slot takes.
pub fn slot_bytes(count: u32) -> u64 {
    (u64::from(count) * 4).next_multiple_of(16).max(16)
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

static GATHER: OnceLock<Result<Pipe, String>> = OnceLock::new();

/// Run-all can reuse an offer or a result the real recording already obtained.
pub(super) fn observed_available() -> Option<bool> {
    GATHER.get().map(Result::is_ok).or_else(|| (!ctx().device_addresses).then_some(false))
}

/// The kernel of a direction: the gather (`detile_native`) or the scatter (`tile_native`), each its own module and pipeline over one layout.
fn pipe_of(tile: bool) -> Result<&'static Pipe, &'static str> {
    static SCATTER: OnceLock<Result<Pipe, String>> = OnceLock::new();
    (if tile { &SCATTER } else { &GATHER })
        .get_or_init(|| build_pipe(tile))
        .as_ref()
        .map_err(|e| pipe_error(tile, e))
}

fn build_pipe(tile: bool) -> Result<Pipe, String> {
    let c = ctx();
    if !c.device_addresses {
        return Err("no buffer device addresses".to_string());
    }
    unsafe {
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * rdna::kernels::DETILE_NATIVE_PC_WORDS as u32 }];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("device detile layout: {e}"))?;
        let code = if tile { rdna::kernels::tile_native() } else { rdna::kernels::detile_native() };
        let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("device detile module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        // The engine's own fixed pipeline, made once without a pipeline cache file.
        let compile = || c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec);
        #[cfg(test)]
        let injected = (!tile).then(|| test_failure::take(Call::DetilePipeline)).flatten();
        #[cfg(test)]
        let compile = || injected.map_or_else(compile, |e| Err((Vec::new(), e)));
        let pipeline = compile().map_err(|(_, e)| format!("device detile pipeline: {e}"));
        c.device.destroy_shader_module(module, None);
        #[cfg(test)]
        if injected.is_some() { c.device.destroy_pipeline_layout(layout, None); }
        Ok(Pipe { pipeline: pipeline?[0], layout })
    }
}

fn pipe_error(tile: bool, e: &str) -> &'static str {
    crate::warn!("native_frame: the device {} kernel is unavailable: {e}", if tile { "tile" } else { "detile" });
    super::images::name::IMAGE_GPU_DETILE_UNAVAILABLE
}

#[cfg(test)]
use crate::gpu::vk::test_failure::{self, Call};

fn pipe() -> Result<&'static Pipe, &'static str> {
    pipe_of(false)
}

/// Whether the device detiler can run (buffer addresses and its pipeline).
pub fn available() -> bool {
    pipe().is_ok()
}

/// Whether the device tiler (the scatter into guest layout) can run: buffer addresses and 8-bit storage through them.
pub fn tile_available() -> bool {
    pipe_of(true).is_ok()
}

/// Records the dispatches of `jobs` into `cb`: one global barrier before (every earlier write is visible to the kernel), one dispatch
/// each, one barrier after (the kernel's writes are visible to the transfer that copies them, and to everything later).
pub fn record(cb: vk::CommandBuffer, jobs: &[Job]) -> Result<(), &'static str> {
    record_dir(cb, jobs, false)
}

/// [`record`] for the scatter: each job's `src` is the tight rows and its `dst` byte 0 of the layer (`rdna::kernels::tile_native`).
/// The barriers are the same: everything before is visible to the kernel, and the kernel's writes to every later reader.
pub fn record_tile(cb: vk::CommandBuffer, jobs: &[Job]) -> Result<(), &'static str> {
    record_dir(cb, jobs, true)
}

fn record_dir(cb: vk::CommandBuffer, jobs: &[Job], tile: bool) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Ok(());
    }
    #[cfg(test)]
    if !tile && test_failure::armed(Call::DetilePipeline) {
        // Exercise pipeline creation for this batch without replacing the shared
        // pipeline that source discovery and concurrently running tests use.
        let Err(why) = build_pipe(false) else { unreachable!("armed detile pipeline creation must fail") };
        return Err(pipe_error(false, &why));
    }
    let pipe = pipe_of(tile)?;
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
            let pc = j.push_constants();
            let mut bytes = [0u8; 4 * PC_WORDS];
            for (dst, w) in bytes.chunks_exact_mut(4).zip(pc) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
            device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            let groups = u64::from(j.invocations()).div_ceil(u64::from(rdna::kernels::DETILE_NATIVE_LOCAL_SIZE)).max(1);
            let gx = groups.min(65535) as u32;
            let gy = u64::from(j.invocations()).div_ceil(u64::from(rdna::kernels::DETILE_NATIVE_ROW)).max(1) as u32;
            device.cmd_dispatch(cb, gx, gy, 1);
        }
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
}

#[cfg(test)]
pub(super) mod command_fixture {
    use ash::vk::{self, Handle};
    use std::{cell::RefCell, ffi::c_void};

    #[derive(Debug, PartialEq, Eq)]
    pub(in crate::gpu::native_frame) enum Command {
        Barrier,
        Bind(vk::PipelineBindPoint, vk::Pipeline),
        Push(vk::PipelineLayout, vk::ShaderStageFlags, u32, Vec<u8>),
        Dispatch([u32; 3]),
    }

    thread_local! {
        static COMMANDS: RefCell<Vec<Command>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "system" fn bind(_: vk::CommandBuffer, point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
        COMMANDS.with_borrow_mut(|ops| ops.push(Command::Bind(point, pipeline)));
    }

    unsafe extern "system" fn push(_: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, size: u32, bytes: *const c_void) {
        // Ash passes a pointer to its input slice for the duration of this call.
        let bytes = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), size as usize) };
        COMMANDS.with_borrow_mut(|ops| ops.push(Command::Push(layout, stages, offset, bytes.to_vec())));
    }

    unsafe extern "system" fn dispatch(_: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        COMMANDS.with_borrow_mut(|ops| ops.push(Command::Dispatch([x, y, z])));
    }

    unsafe extern "system" fn barrier(_: vk::CommandBuffer, _: *const vk::DependencyInfo<'_>) {
        COMMANDS.with_borrow_mut(|ops| ops.push(Command::Barrier));
    }

    /// Record the production Vulkan calls using a local function table and synthetic handles.
    pub(in crate::gpu::native_frame) fn after_game_push(record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Vec<Command> {
        let missing = |_: &std::ffi::CStr| std::ptr::null();
        let mut f0 = ash::DeviceFnV1_0::load(missing);
        f0.cmd_bind_pipeline = bind;
        f0.cmd_push_constants = push;
        f0.cmd_dispatch = dispatch;
        let mut f3 = ash::DeviceFnV1_3::load(missing);
        f3.cmd_pipeline_barrier2 = barrier;
        let device = ash::Device::from_parts_1_3(
            vk::Device::from_raw(1), f0, ash::DeviceFnV1_1::load(missing), ash::DeviceFnV1_2::load(missing), f3,
        );
        let cb = vk::CommandBuffer::from_raw(2);
        COMMANDS.with_borrow_mut(Vec::clear);
        let mut game = [0; super::super::bindless::PUSH_BYTES as usize];
        game[8..12].copy_from_slice(&7u32.to_le_bytes());
        game[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        unsafe {
            device.cmd_push_constants(cb, vk::PipelineLayout::from_raw(3), super::super::bindless::PUSH_RANGE[0].stage_flags, 0, &game);
        }
        record(&device, cb);
        COMMANDS.with_borrow_mut(|ops| std::mem::take(ops).into_iter().skip(1).collect())
    }

    pub(in crate::gpu::native_frame) fn compute_push(layout: vk::PipelineLayout, words: &[u32]) -> Command {
        let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        Command::Push(layout, vk::ShaderStageFlags::COMPUTE, 0, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::super::detile::{NativeLayout, SurfaceDesc};
    use super::command_fixture::{Command, after_game_push, compute_push};
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn dq_tile_and_detile_push_each_destination_after_their_pipeline_bind() {
        let mut words = [0u32; 28];
        words[6] = 2 << 24;
        words[7] = 64;
        let first = Job { src: 0x1_0000_0020, dst: 0x2_0000_0040, words };
        words[7] = 65;
        let second = Job { src: first.dst, dst: 0x3_0000_0060, words };
        let expected_push = |layout, prefix: [u32; 4], words: &[u32; 28]| {
            let mut expected = [0u32; 32];
            expected[..4].copy_from_slice(&prefix);
            expected[4..].copy_from_slice(words);
            compute_push(layout, &expected)
        };
        // Both directions use this recorder with their own pipeline and layout.
        for (pipeline, layout) in [(10, 11), (20, 21)] {
            let pipe = Pipe { pipeline: vk::Pipeline::from_raw(pipeline), layout: vk::PipelineLayout::from_raw(layout) };
            let commands = after_game_push(|device, cb| record_jobs(device, cb, &pipe, &[first, second]));
            assert_eq!(commands, [
                Command::Barrier,
                Command::Bind(vk::PipelineBindPoint::COMPUTE, pipe.pipeline),
                expected_push(pipe.layout, [0x20, 1, 0x40, 2], &first.words),
                Command::Dispatch([1, 1, 1]),
                expected_push(pipe.layout, [0x40, 2, 0x60, 3], &second.words),
                Command::Dispatch([2, 1, 1]),
                Command::Barrier,
            ]);
        }
        assert!(after_game_push(|_, cb| {
            record(cb, &[]).unwrap();
            record_tile(cb, &[]).unwrap();
        }).is_empty());
    }

    /// The kernel's address arithmetic on the CPU, from the words `device_words` gives: the byte offset of element `el` of the part.
    fn emulate(w: &[u32; 28], el: u32) -> u32 {
        let (src_off, ww, hh, tx, ty, pitch, shifts, zxor, slab) = (w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[8], w[11]);
        let thick = shifts >> 31 != 0;
        let (bl, lw, lh) = (shifts & 0xff, (shifts >> 8) & 0xff, (shifts >> 16) & 0xff);
        let (x, t) = (el % ww, el / ww);
        let (y, z) = (t % hh, t / hh);
        let (x, y) = if thick { (x, y) } else { (x + tx, y + ty) };
        let mut inner = 0;
        for i in 0..16 {
            let m = w[12 + i];
            let (mx, my, mz) = if thick { (m & 0xff, (m >> 8) & 0xff, (m >> 16) & 0xff) } else { (m & 0xffff, m >> 16, 0) };
            inner |= (((x & mx).count_ones() + (y & my).count_ones() + (z & mz).count_ones()) & 1) << i;
        }
        let slabs = if thick { (z >> ty) * slab } else { 0 };
        src_off + ((((y >> lh) * pitch + (x >> lw)) << bl)) + slabs + (inner ^ zxor)
    }

    const FMT_BY_LOG2: [u16; 5] = [1, 14, 56, 64, 77];
    const FMT_REPACKED: [u16; 2] = [44, 48];
    const FMT_BC8: u16 = 170;
    const FMT_BC16: u16 = 182;

    fn desc(sw_mode: u32, format: u16, width: u32, height: u32, levels: u32, slices: u32) -> SurfaceDesc {
        SurfaceDesc { sw_mode, format, width, height, levels, slices, linear_pitch: (sw_mode == 0).then(|| width.next_multiple_of(64)) }
    }

    /// Every layout the upload path decodes: linear, the thin patterned modes (256 B, 4 KiB, 64 KiB, the game's 24 and 27), mip tails,
    /// slices past the first, element sizes 1 to 16 bytes and BCn blocks.
    pub(super) fn layouts() -> Vec<(String, NativeLayout, u32)> {
        let mut out = Vec::new();
        let mut formats: Vec<(String, u16)> = FMT_BY_LOG2.iter().enumerate().map(|(e, f)| (format!("{}B", 1 << e), *f)).collect();
        formats.push(("BC1".into(), FMT_BC8));
        formats.push(("BC7".into(), FMT_BC16));
        // The repacked 10_10_10_2 texels (two of the six number kinds): 4-byte elements the kernels rotate by two bits (`DETILE_NATIVE_ROTATE`).
        formats.push(("R10A2 unorm".into(), FMT_REPACKED[0]));
        formats.push(("R10A2 uint".into(), FMT_REPACKED[1]));
        for (name, fmt) in formats {
            for (sw, w, h, lv, sl) in [(0u32, 100u32, 70u32, 1u32, 2u32), (1, 70, 40, 1, 1), (2, 70, 40, 3, 1), (5, 130, 77, 5, 1), (6, 90, 50, 4, 3), (9, 130, 77, 6, 1), (10, 130, 77, 6, 3), (24, 257, 129, 5, 2), (27, 300, 200, 7, 3), (27, 64, 64, 1, 4), (27, 17, 9, 5, 2)] {
                let d = desc(sw, fmt, w, h, lv, sl);
                // The ungated layout: the address rule is what is tested, not the proof gates of `for_game`.
                if let Ok(l) = NativeLayout::new_evidence(&d, super::super::detile::GAME_PIPES) {
                    out.push((format!("{name} mode {sw} {w}x{h} levels {lv}"), l, sl));
                }
            }
        }
        out
    }

    /// The words reproduce the layout's own offsets, element by element, for every mip and layer of each layout the upload path decodes.
    #[test]
    fn the_kernel_words_reproduce_every_layout_offset() {
        let (mut checked, mut layouts) = (0u64, 0);
        for (name, layout, slices) in self::layouts() {
            layouts += 1;
            for layer in 0..slices {
                for mip in 0..layout.mips.len() {
                    let m = &layout.mips[mip];
                    let words = layout.device_words(mip, layer, 0, layout.slice_size).expect("words");
                    for el in 0..m.width * m.height {
                        let (x, y) = (el % m.width, el / m.width);
                        let want = layout.offset(mip, layer, x, y) - layer as u64 * layout.slice_size;
                        assert_eq!(u64::from(emulate(&words, el)), want, "{name} mip {mip} layer {layer} element {el}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(layouts > 40 && checked > 100_000, "layouts {layouts}, checked {checked}");
    }

    /// A thick 3D volume (mode 9) in each element size.
    #[test]
    fn the_kernel_words_reproduce_a_volume() {
        for (e, fmt) in FMT_BY_LOG2.iter().enumerate() {
            let d = SurfaceDesc { sw_mode: 9, format: *fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            let layout = NativeLayout::for_game_3d(&d).unwrap_or_else(|r| panic!("{e}: {r}"));
            let t = layout.thick.as_ref().unwrap();
            let words = layout.device_words(0, 0, 0, layout.slice_size).expect("words");
            for el in 0..37 * 21 * t.depth {
                let (x, y, z) = (el % 37, (el / 37) % 21, el / (37 * 21));
                assert_eq!(u64::from(emulate(&words, el)), layout.offset_3d(x, y, z), "{e}: {x},{y},{z}");
            }
        }
    }

    /// The dispatch of a job is one invocation an element of 4, 8 or 16 bytes (its dwords) and one a dword for the 1 and 2 byte elements: for
    /// every layout the upload path decodes and a volume of each element size, every (mip, layer), `invocations` is `ceil(count / n)` with n the
    /// element's dwords (1 for the smaller elements), the invocations cover every output dword and a wide element's dwords are whole elements.
    #[test]
    fn a_job_is_one_invocation_an_element_of_four_bytes_or_more() {
        let mut all: Vec<(String, NativeLayout, u32)> = layouts();
        for (e, fmt) in FMT_BY_LOG2.iter().enumerate() {
            let d = SurfaceDesc { sw_mode: 9, format: *fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            all.push((format!("volume {}B", 1 << e), NativeLayout::for_game_3d(&d).unwrap(), 1));
        }
        let (mut checked, mut wide) = (0u32, 0u32);
        for (name, layout, slices) in all {
            let n = (1u32 << layout.elem_log2) / 4;
            let mips = if layout.thick.is_some() { 1 } else { layout.mips.len() };
            for z in 0..slices {
                for mip in 0..mips {
                    let words = layout.device_words(mip, z, 0, layout.slice_size).expect("words");
                    let job = Job { src: 0, dst: 0, words };
                    let per = n.max(1);
                    assert_eq!(job.invocations(), job.count().div_ceil(per), "{name} mip {mip} layer {z}");
                    assert!(u64::from(job.invocations()) * u64::from(per) >= u64::from(job.count()), "{name}: the invocations cover the output");
                    if n >= 1 {
                        assert_eq!(job.count() % per, 0, "{name} mip {mip} layer {z}: a wide element's dwords are whole elements");
                        wide += 1;
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 300 && wide > 100, "checked {checked}, wide {wide}");
        // A 1 and a 2 byte element keep one invocation a dword (the words say it in bits 24..26 of the shifts word).
        let mut w = [0u32; 28];
        w[7] = 1000;
        for (e, want) in [(0u32, 1000u32), (1, 1000), (2, 1000), (3, 500), (4, 250)] {
            w[6] = e << 24;
            assert_eq!(Job { src: 0, dst: 0, words: w }.invocations(), want, "elem_log2 {e}");
        }
        w[7] = 1001;
        w[6] = 3 << 24;
        assert_eq!(Job { src: 0, dst: 0, words: w }.invocations(), 501, "an odd count is covered");
    }

    #[test]
    fn the_kernels_push_constants_are_the_jobs() {
        assert_eq!(rdna::kernels::DETILE_NATIVE_PC_WORDS, PC_WORDS);
        assert_eq!(rdna::kernels::DETILE_NATIVE_LOCAL_SIZE, 64);
    }

    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }

    /// Needs a device: `cargo test ... the_detile_on_the_device_equals_the_cpu -- --ignored`. Random bytes in a buffer, every layout
    /// of `layouts` and a volume of each element size, every (mip, layer): the kernel's output is byte for byte what the CPU detiler
    /// gives, for the whole layer and for an interval [lo, hi) that cuts dwords (bytes outside it read as zero).
    #[test]
    #[ignore]
    fn the_detile_on_the_device_equals_the_cpu() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::issue::seam::Recorder;
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let c = ctx();
        assert!(available());
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let mut all: Vec<(String, NativeLayout, u32)> = layouts();
        for (e, fmt) in [1u16, 14, 56, 64, 77].iter().enumerate() {
            let d = SurfaceDesc { sw_mode: 9, format: *fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            all.push((format!("volume {}B", 1 << e), NativeLayout::for_game_3d(&d).unwrap(), 1));
        }
        for fmt in FMT_REPACKED {
            let d = SurfaceDesc { sw_mode: 9, format: fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            all.push((format!("volume repacked {fmt}"), NativeLayout::for_game_3d(&d).unwrap(), 1));
        }
        let mut compared = 0u64;
        for (name, layout, slices) in all {
            for (lo, hi) in [(0, layout.slice_size), (layout.slice_size / 3 + 1, layout.slice_size * 2 / 3 + 3)] {
                let (sbuf, _, sp) = c.host_buffer(layout.slice_size * slices as u64 + 64, usage).unwrap();
                let (dbuf, _, dp) = c.host_buffer(layout.slice_size * slices as u64 * 2 + 4096, usage).unwrap();
                let (saddr, daddr) = (c.buffer_address(sbuf), c.buffer_address(dbuf));
                let bytes = noise((layout.slice_size * slices as u64) as usize, name.len() as u64 * 977 + lo);
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), sp, bytes.len()) };
                unsafe { std::ptr::write_bytes(dp, 0xEE, layout.slice_size as usize * slices as usize * 2 + 4096) };
                let mut jobs = Vec::new();
                let mut expect: Vec<(u64, Vec<u8>)> = Vec::new();
                let mut at = 0u64;
                for z in 0..slices {
                    // The layer as the CPU path holds it: its bytes in [lo, hi), zero elsewhere.
                    let mut layer = vec![0u8; layout.slice_size as usize];
                    let base = z as usize * layout.slice_size as usize;
                    layer[lo as usize..hi as usize].copy_from_slice(&bytes[base + lo as usize..base + hi as usize]);
                    let mips = if layout.thick.is_some() { 1 } else { layout.mips.len() };
                    for mip in 0..mips {
                        let m = &layout.mips[mip];
                        let words = layout.device_words(mip, z, lo, hi).expect("words");
                        let mut out = vec![0u8; m.width as usize * m.height as usize * (1usize << layout.elem_log2)];
                        let want = if layout.thick.is_some() {
                            let t = layout.thick.as_ref().unwrap();
                            out = vec![0u8; m.texel_w as usize * m.texel_h as usize * t.depth as usize * (1usize << layout.elem_log2)];
                            layout.detile_volume_into(&layer, &mut out);
                            out
                        } else {
                            layout.detile_mip_of_slice_into(&layer, mip, z, &mut out);
                            out
                        };
                        jobs.push(Job { src: saddr + base as u64, dst: daddr + at, words });
                        expect.push((at, want));
                        at += slot_bytes(words[7]);
                    }
                }
                let cb = rec.cmd();
                record(cb, &jobs).unwrap();
                rec.submit_wait().unwrap();
                for (at, want) in &expect {
                    let got = unsafe { std::slice::from_raw_parts(dp.add(*at as usize), want.len()) };
                    assert!(got == &want[..], "{name} [{lo}, {hi}) at {at}: first difference at byte {:?}", got.iter().zip(want).position(|(a, b)| a != b));
                    compared += want.len() as u64;
                }
            }
        }
        assert!(compared > 1_000_000, "compared {compared}");
    }

    /// The scatter kernel's per-invocation work on the CPU, from the same words: invocation `o` takes tight dword `o` and stores the bytes
    /// of its elements (`rdna::kernels::tile_native`: elements of 4 bytes and up a dword at a time when aligned and inside [lo, hi), else
    /// byte by byte; 1 and 2 byte elements byte by byte). `writes` counts the stores to each byte of the layer.
    fn emulate_tile(w: &[u32; 28], tight: &[u8], guest: &mut [u8], writes: &mut [u8]) {
        let (ww, hh, depth_w, shifts, count, lo, hi) = (w[1], w[2], w[3], w[6], w[7], w[9], w[10]);
        let thick = shifts >> 31 != 0;
        let e = (shifts >> 24) & 7;
        let total = ww * hh * if thick { depth_w } else { 1 };
        let mut put = |a: u32, v: u8| {
            if a >= lo && a < hi {
                guest[a as usize] = v;
                writes[a as usize] += 1;
            }
        };
        for o in 0..count {
            let tv = u32::from_le_bytes(tight[4 * o as usize..4 * o as usize + 4].try_into().unwrap());
            // The repack bit: the tight dword is the Vulkan image's texel, the guest's is rotated left by two (`unpack_texel`).
            let tv = if shifts >> 30 & 1 != 0 { tv.rotate_left(2) } else { tv };
            if e >= 2 {
                let q = e - 2;
                let (el, kb) = (o >> q, (o & ((1 << q) - 1)) << 2);
                if el >= total {
                    continue;
                }
                let off = emulate(w, el) + kb;
                for j in 0..4 {
                    put(off + j, (tv >> (8 * j)) as u8);
                }
            } else {
                for j in 0..(4u32 >> e) {
                    let el = (o << (2 - e)) + j;
                    if el >= total {
                        continue;
                    }
                    let off = emulate(w, el);
                    let v = (tv >> (j << (e + 3))) & ((1u32 << (8 << e)) - 1);
                    for bi in 0..(1u32 << e) {
                        put(off + bi, (v >> (8 * bi)) as u8);
                    }
                }
            }
        }
    }

    /// The tight rows (or volume) of (mip, layer) in `layout`: random bytes, and the layer's size.
    fn tight_rows(layout: &NativeLayout, mip: usize, seed: u64) -> Vec<u8> {
        let m = &layout.mips[mip];
        let n = match &layout.thick {
            Some(t) => m.texel_w as usize * m.texel_h as usize * t.depth as usize,
            None => m.width as usize * m.height as usize,
        };
        noise(n << layout.elem_log2, seed)
    }

    /// The scatter writes exactly the bytes of the elements inside [lo, hi), each once (the address rule is injective over the elements),
    /// leaves every other byte alone, and equals `tile_mip` of the CPU path; the gather of what it wrote gives the rows back.
    #[test]
    fn the_tile_kernel_is_the_exact_inverse_of_the_detile_kernel() {
        let (mut compared, mut layouts_n) = (0u64, 0);
        let mut all: Vec<(String, NativeLayout, u32)> = layouts();
        for (e, fmt) in FMT_BY_LOG2.iter().enumerate() {
            let d = SurfaceDesc { sw_mode: 9, format: *fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            all.push((format!("volume {}B", 1 << e), NativeLayout::for_game_3d(&d).unwrap(), 1));
        }
        for fmt in FMT_REPACKED {
            let d = SurfaceDesc { sw_mode: 9, format: fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            all.push((format!("volume repacked {fmt}"), NativeLayout::for_game_3d(&d).unwrap(), 1));
        }
        for (name, layout, slices) in all {
            layouts_n += 1;
            for z in 0..slices {
                let mips = if layout.thick.is_some() { 1 } else { layout.mips.len() };
                for mip in 0..mips {
                    let ss = layout.slice_size as usize;
                    for (lo, hi) in [(0, layout.slice_size), (layout.slice_size / 3 + 1, layout.slice_size * 2 / 3 + 3)] {
                        let words = layout.device_words(mip, z, lo, hi).expect("words");
                        let tight = tight_rows(&layout, mip, (z as u64 + 1) * 31 + mip as u64 * 7 + lo);
                        let mut padded = tight.clone();
                        padded.resize((words[7] as usize) * 4, 0);
                        let pattern: Vec<u8> = noise(ss * slices as usize, 99 + lo);
                        let mut guest = pattern.clone();
                        let mut writes = vec![0u8; ss];
                        emulate_tile(&words, &padded, &mut guest[z as usize * ss..(z as usize + 1) * ss], &mut writes);
                        assert!(writes.iter().all(|c| *c <= 1), "{name} mip {mip} layer {z}: a byte is written twice");
                        let written: usize = writes.iter().map(|c| *c as usize).sum();
                        let in_range = ((hi - lo) as usize).min(ss);
                        assert!(written <= tight.len() && written <= in_range, "{name} mip {mip}: wrote {written} of {} tight bytes", tight.len());
                        if layout.thick.is_none() {
                            // The CPU path's inverse on the same pattern, outside [lo, hi) restored.
                            let mut want = pattern.clone();
                            layout.tile_mip(&tight, mip, z, &mut want[..(z as usize + 1) * ss]).expect("tile_mip");
                            for i in 0..ss {
                                if (i as u64) < lo || (i as u64) >= hi {
                                    want[z as usize * ss + i] = pattern[z as usize * ss + i];
                                }
                            }
                            assert!(want == guest, "{name} mip {mip} layer {z} [{lo}, {hi}): differs from tile_mip at {:?}", want.iter().zip(&guest).position(|(a, b)| a != b));
                        }
                        if lo == 0 && hi == layout.slice_size {
                            // The whole layer: every tight byte landed once, and the gather of the layer gives the rows back.
                            assert_eq!(written, tight.len(), "{name} mip {mip} layer {z}");
                            let layer = &guest[z as usize * ss..(z as usize + 1) * ss];
                            let mut back = vec![0u8; tight.len()];
                            if layout.thick.is_some() {
                                layout.detile_volume_into(layer, &mut back);
                            } else {
                                layout.detile_mip_of_slice_into(layer, mip, z, &mut back);
                            }
                            assert!(back == tight, "{name} mip {mip} layer {z}: round trip");
                        }
                        compared += tight.len() as u64;
                    }
                }
            }
        }
        assert!(layouts_n > 40 && compared > 1_000_000, "layouts {layouts_n}, compared {compared}");
    }

    /// Needs a device: `cargo test ... the_tile_on_the_device_equals_the_cpu -- --ignored`. Random rows scattered into a patterned buffer
    /// by `tile_native`: byte for byte what `tile_mip` makes of the same pattern (padding and the bytes outside [lo, hi) untouched), for
    /// every layout of `layouts` and a volume of each element size, every (mip, layer); then `detile_native` over the result gives the
    /// rows back (the round trip on the device).
    #[test]
    #[ignore]
    fn the_tile_on_the_device_equals_the_cpu() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::issue::seam::Recorder;
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        let c = ctx();
        assert!(tile_available() && available());
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let mut all: Vec<(String, NativeLayout, u32)> = layouts();
        for (e, fmt) in [1u16, 14, 56, 64, 77].iter().enumerate() {
            let d = SurfaceDesc { sw_mode: 9, format: *fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            all.push((format!("volume {}B", 1 << e), NativeLayout::for_game_3d(&d).unwrap(), 1));
        }
        for fmt in FMT_REPACKED {
            let d = SurfaceDesc { sw_mode: 9, format: fmt, width: 37, height: 21, levels: 1, slices: 13, linear_pitch: None };
            all.push((format!("volume repacked {fmt}"), NativeLayout::for_game_3d(&d).unwrap(), 1));
        }
        let mut compared = 0u64;
        for (name, layout, slices) in all {
            let ss = layout.slice_size as usize;
            for (lo, hi) in [(0, layout.slice_size), (layout.slice_size / 3 + 1, layout.slice_size * 2 / 3 + 3)] {
                let (gbuf, _, gp) = c.host_buffer((ss * slices as usize) as u64 + 64, usage).unwrap();
                let (tbuf, _, tp) = c.host_buffer((ss * slices as usize * 2 + 4096) as u64, usage).unwrap();
                let (rbuf, _, rp) = c.host_buffer((ss * slices as usize * 2 + 4096) as u64, usage).unwrap();
                let (gaddr, taddr, raddr) = (c.buffer_address(gbuf), c.buffer_address(tbuf), c.buffer_address(rbuf));
                let pattern = noise(ss * slices as usize, name.len() as u64 * 131 + lo);
                unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), gp, pattern.len()) };
                unsafe { std::ptr::write_bytes(rp, 0xEE, ss * slices as usize * 2 + 4096) };
                let mut want = pattern.clone();
                let (mut jobs, mut back_jobs) = (Vec::new(), Vec::new());
                let mut tights: Vec<(u64, Vec<u8>)> = Vec::new();
                let mut at = 0u64;
                let mips = if layout.thick.is_some() { 1 } else { layout.mips.len() };
                for z in 0..slices {
                    for mip in 0..mips {
                        let words = layout.device_words(mip, z, lo, hi).expect("words");
                        let tight = tight_rows(&layout, mip, (z as u64 + 1) * 17 + mip as u64 * 5 + lo);
                        unsafe { std::ptr::copy_nonoverlapping(tight.as_ptr(), tp.add(at as usize), tight.len()) };
                        if layout.thick.is_none() {
                            let before = want.clone();
                            layout.tile_mip(&tight, mip, z, &mut want[..(z as usize + 1) * ss]).expect("tile_mip");
                            for i in 0..ss {
                                if (i as u64) < lo || (i as u64) >= hi {
                                    want[z as usize * ss + i] = before[z as usize * ss + i];
                                }
                            }
                        }
                        jobs.push(Job { src: taddr + at, dst: gaddr + (z as usize * ss) as u64, words });
                        back_jobs.push(Job { src: gaddr + (z as usize * ss) as u64, dst: raddr + at, words });
                        tights.push((at, tight));
                        at += slot_bytes(words[7]);
                    }
                }
                let cb = rec.cmd();
                record_tile(cb, &jobs).unwrap();
                rec.submit_wait().unwrap();
                if layout.thick.is_none() {
                    let got = unsafe { std::slice::from_raw_parts(gp, pattern.len()) };
                    assert!(got == &want[..], "{name} [{lo}, {hi}): the scatter differs from tile_mip at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
                }
                if lo == 0 && hi == layout.slice_size {
                    let cb = rec.cmd();
                    record(cb, &back_jobs).unwrap();
                    rec.submit_wait().unwrap();
                    for (at, tight) in &tights {
                        let got = unsafe { std::slice::from_raw_parts(rp.add(*at as usize), tight.len()) };
                        assert!(got == &tight[..], "{name}: round trip differs at byte {:?}", got.iter().zip(tight).position(|(a, b)| a != b));
                        compared += tight.len() as u64;
                    }
                }
            }
        }
        assert!(compared > 500_000, "compared {compared}");
    }
    /// Needs a device: `lane_test.sh <lane> the_handoff_stages_on_the_device --include-ignored`. Where the GPU time of one handoff of a
    /// patterned RGBA16F surface (guest format 71, swizzle mode 27) goes at 1920 x 1080 and 3840 x 2160: the device-local arena's cell, the
    /// four commands of a handoff each between two `vkCmdWriteTimestamp`s: the write-back's `vkCmdCopyImageToBuffer`, the tile kernel,
    /// the detile kernel and the refill's `vkCmdCopyBufferToImage`. Warm means of rounds 1.. (round 0 is cold). Prints the device name.
    #[test]
    #[ignore]
    fn the_handoff_stages_on_the_device() {
        use super::super::issue::seam::{Recorder, Use};
        crate::gpu::vk::init().unwrap();
        let c = ctx();
        assert!(available() && tile_available());
        eprintln!("handoff_stages: device {:?}, timestampPeriod {} ns", c.device_name, c.limits.timestamp_period);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        for (w, h) in [(1920u32, 1080u32), (3840, 2160)] {
            let layout = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 71, width: w, height: h, levels: 1, slices: 1, linear_pitch: None }, super::super::detile::GAME_PIPES).expect("layout");
            let words = layout.device_words(0, 0, 0, layout.slice_size).expect("words");
            let tight = slot_bytes(words[7]);
            let (arena, _) = c.device_buffer(layout.slice_size + 64, usage).unwrap();
            let (stage_a, _, addr_a) = c.device_buffer_addressed(tight, usage).unwrap();
            let (stage_b, _, addr_b) = c.device_buffer_addressed(tight, usage).unwrap();
            let arena_addr = c.buffer_address(arena);
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R16G16B16A16_SFLOAT)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = unsafe { c.device.create_image(&ci, None) }.unwrap();
            let _memory = {
                let m = c.alloc(unsafe { c.device.get_image_memory_requirements(image) }, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
                unsafe { c.device.bind_image_memory(image, m, 0) }.unwrap();
                m
            };
            let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
            let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
            let pool = unsafe { c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(5), None) }.unwrap();
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })];
            let mut stages = vec![[0f64; 4]; 0];
            for _round in 0..6 {
                let stamp = |cb: vk::CommandBuffer, i: u32| unsafe { c.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::ALL_COMMANDS, pool, i) };
                let cb = rec.cmd();
                unsafe { c.device.cmd_reset_query_pool(cb, pool, 0, 5) };
                rec.image_use(image, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
                let cb = rec.cmd();
                stamp(cb, 0);
                unsafe { c.device.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage_a, &region) };
                stamp(cb, 1);
                record_tile(cb, &[Job { src: addr_a, dst: arena_addr, words }]).unwrap();
                stamp(cb, 2);
                record(cb, &[Job { src: arena_addr, dst: addr_b, words }]).unwrap();
                stamp(cb, 3);
                rec.image_use(image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
                let cb = rec.cmd();
                unsafe { c.device.cmd_copy_buffer_to_image(cb, stage_b, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region) };
                stamp(cb, 4);
                rec.submit_wait().unwrap();
                let mut t = [0u64; 5];
                unsafe { c.device.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.unwrap();
                let us = |a: u64, b: u64| (b - a) as f64 * f64::from(c.limits.timestamp_period) / 1000.0;
                stages.push([us(t[0], t[1]), us(t[1], t[2]), us(t[2], t[3]), us(t[3], t[4])]);
            }
            let warm = |i: usize| stages[1..].iter().map(|s| s[i]).sum::<f64>() / (stages.len() - 1) as f64;
            eprintln!(
                "handoff_stages: {w}x{h} RGBA16F mode 27, one {} MB cell, warm mean us: copy_image_to_buffer {:.0}, tile kernel {:.0}, detile kernel {:.0}, copy_buffer_to_image {:.0}; total {:.0}",
                layout.slice_size >> 20, warm(0), warm(1), warm(2), warm(3), warm(0) + warm(1) + warm(2) + warm(3)
            );
            unsafe { c.device.destroy_query_pool(pool, None) };
        }
    }

    /// Needs a device: `cargo test ... recorders_made_and_dropped -- --ignored`. Threads that each make a recorder, run one submission and
    /// drop it (what every device test does) beside each other: nothing is lost and every thread reads what its own work wrote. A drop
    /// that waits for the whole device while another thread submits breaks Vulkan's rule that a queue is used by one thread at a time
    /// (`vkDeviceWaitIdle`: "host access to all VkQueue objects created from device must be externally synchronized"): the device is
    /// lost (a graphics exception in the driver's log), or another thread's work comes back wrong or never ends.
    #[test]
    #[ignore]
    fn recorders_made_and_dropped_beside_each_other_keep_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use super::super::issue::seam::Recorder;
        crate::gpu::vk::init().unwrap();
        let threads: Vec<_> = (0..6u32)
            .map(|t| {
                std::thread::spawn(move || {
                    let c = ctx();
                    let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER;
                    for i in 0..40u32 {
                        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
                        let mut rec = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
                        let (buf, mem, p) = c.host_buffer(4096, usage).unwrap();
                        let v = t * 1000 + i + 1;
                        let cb = rec.cmd();
                        unsafe { c.device.cmd_fill_buffer(cb, buf, 0, 4096, v) };
                        rec.submit_wait().unwrap_or_else(|e| panic!("thread {t} round {i}: {e}"));
                        let got = unsafe { std::slice::from_raw_parts(p as *const u32, 1024) };
                        assert!(got.iter().all(|&w| w == v), "thread {t} round {i}: the buffer holds {:#x} not {v:#x}", got.iter().copied().find(|&w| w != v).unwrap_or(0));
                        drop(rec);
                        unsafe {
                            c.device.destroy_buffer(buf, None);
                            c.device.free_memory(mem, None);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }
}
