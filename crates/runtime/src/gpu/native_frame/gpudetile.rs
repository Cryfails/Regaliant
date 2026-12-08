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
//! the size of the image's bytes, held until the frame's fence.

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
}

/// The output dwords of a (mip, layer) rounded up to the staging alignment (16 bytes): the bytes the staging slot takes.
pub fn slot_bytes(count: u32) -> u64 {
    (u64::from(count) * 4).next_multiple_of(16).max(16)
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
            let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * rdna::kernels::DETILE_NATIVE_PC_WORDS as u32 }];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).map_err(|e| format!("device detile layout: {e}"))?;
            let code = rdna::kernels::detile_native();
            let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("device detile module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            // The engine's own fixed pipeline, made once (as the resolver's): no pipeline cache file of the old front end.
            let pipeline = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec).map_err(|(_, e)| format!("device detile pipeline: {e}"));
            c.device.destroy_shader_module(module, None);
            Ok(Pipe { pipeline: pipeline?[0], layout })
        }
    })
    .as_ref()
    .map_err(|e| {
        crate::warn!("native_frame: the device detile kernel is unavailable: {e}");
        super::images::name::IMAGE_GPU_DETILE_UNAVAILABLE
    })
}

/// Whether the device detiler can run (buffer addresses and its pipeline).
pub fn available() -> bool {
    pipe().is_ok()
}

/// Records the dispatches of `jobs` into `cb`: one global barrier before (every earlier write is visible to the kernel), one dispatch
/// each, one barrier after (the kernel's writes are visible to the transfer that copies them, and to everything later).
pub fn record(cb: vk::CommandBuffer, jobs: &[Job]) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Ok(());
    }
    let pipe = pipe()?;
    let c = ctx();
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
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        for j in jobs {
            let pc = j.push_constants();
            let bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            let groups = u64::from(j.count()).div_ceil(u64::from(rdna::kernels::DETILE_NATIVE_LOCAL_SIZE)).max(1);
            let gx = groups.min(65535) as u32;
            let gy = u64::from(j.count()).div_ceil(u64::from(rdna::kernels::DETILE_NATIVE_ROW)).max(1) as u32;
            c.device.cmd_dispatch(cb, gx, gy, 1);
        }
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::detile::{NativeLayout, SurfaceDesc};
    use super::*;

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
}
