//! Device tests of the engine's multisampled image kernels (`rdna::kernels::msaa_image_store` and `msaa_image_load`, driven by `msaaimg::record`): they
//! make real multisampled images on the real device, write known fragment bytes through the store kernel, read them back through the load kernel and
//! compare every byte. Each needs a device and is `#[ignore]`d like the other device tests
//! (`DS_VK_VALIDATION=1 VK_ADD_LAYER_PATH=<layer dir> cargo test ... devmsaa -- --ignored --test-threads=1`, small, no game boot).
//!
//! What they prove, on the device the machine has:
//! - for every sample count 2, 4, 8 and every element size 1, 2, 4, 8, 16 bytes the device lists for a storage image of that shape (the shape and the
//!   report are `msaaimg::shape`'s, the device's own `vkGetPhysicalDeviceImageFormatProperties`), every byte of every sample of every pixel of two array
//!   layers comes back as it went in (a size that is not a multiple of the 64 invocations of a group, so the last group is partly past the count);
//! - must change nothing: a second store into layer 0 leaves layer 1 as the first store made it, and the bytes between two sample planes of the buffer
//!   (the stride's padding) are never written by the load kernel;
//! - the Khronos validation layer reports no error while the images, views, pipelines and dispatches are made (the test refuses to run without
//!   `DS_VK_VALIDATION`, which makes the engine's own debug messenger, `gpu::vk::VALIDATION_ERRORS`).
//!
//! A combination the device does not list (a count, or no multisampled storage image at all) is skipped with the reason printed; it is not a pass of
//! that combination, and the test names how many ran. The made-up device reports are the pure tests' (`msaaimg::tests`).

use super::super::msaaimg::{self, Job};
use crate::gpu::vk::{ctx, init};
use ash::vk;
use std::sync::atomic::Ordering;

const W: u32 = 37;
const H: u32 = 19;
const LAYERS: u32 = 2;
const SENTINEL: u8 = 0xcd;

/// A host-visible buffer with a device address.
struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    size: usize,
}

impl Buf {
    fn new(size: usize, fill: u8) -> Buf {
        Buf::with_usage(size, fill, vk::BufferUsageFlags::STORAGE_BUFFER)
    }

    fn with_usage(size: usize, fill: u8, usage: vk::BufferUsageFlags) -> Buf {
        let c = ctx();
        let (buf, mem, ptr) = c.host_buffer(size as u64, usage).expect("host buffer");
        unsafe { std::ptr::write_bytes(ptr, fill, size) };
        Buf { buf, mem, ptr, addr: c.buffer_address(buf), size }
    }

    fn write(&self, at: usize, bytes: &[u8]) {
        assert!(at + bytes.len() <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(at), bytes.len()) };
    }

    fn read(&self) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }.to_vec()
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.device.unmap_memory(self.mem);
            c.device.destroy_buffer(self.buf, None);
            c.device.free_memory(self.mem, None);
        }
    }
}

/// A deterministic byte pattern.
fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

/// The format of each element size (every one has a colour attachment use and an unsigned integer view of its size).
fn format_of(bytes: u32) -> vk::Format {
    match bytes {
        1 => vk::Format::R8_UNORM,
        2 => vk::Format::R8G8_UNORM,
        4 => vk::Format::R8G8B8A8_UNORM,
        8 => vk::Format::R16G16B16A16_UNORM,
        16 => vk::Format::R32G32B32A32_SFLOAT,
        _ => unreachable!(),
    }
}

/// One image on the device with its storage view and memory.
struct Img {
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
}

impl Img {
    fn new(format: vk::Format, samples: u32, shape: &msaaimg::Shape) -> Result<Img, String> {
        let c = ctx();
        unsafe {
            let ci = vk::ImageCreateInfo::default()
                .flags(shape.flags)
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: W, height: H, depth: 1 })
                .mip_levels(1)
                .array_layers(LAYERS)
                .samples(shape.offer.flag)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(shape.usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = c.device.create_image(&ci, None).map_err(|e| format!("vkCreateImage ({samples} samples): {e}"))?;
            let req = c.device.get_image_memory_requirements(image);
            let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local memory type")?;
            let mem = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).map_err(|e| format!("vkAllocateMemory: {e}"))?;
            c.device.bind_image_memory(image, mem, 0).map_err(|e| format!("vkBindImageMemory: {e}"))?;
            let key = msaaimg::storage_key(format, LAYERS).map_err(|e| e.to_string())?;
            let vi = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(vk::Format::from_raw(key.format)).subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: LAYERS,
            });
            let view = c.device.create_image_view(&vi, None).map_err(|e| format!("vkCreateImageView: {e}"))?;
            Ok(Img { image, mem, view })
        }
    }
}

impl Drop for Img {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.device.destroy_image_view(self.view, None);
            crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, self.image);
            c.device.free_memory(self.mem, None);
        }
    }
}

/// Records and runs `body` in one command buffer (the image moved to `GENERAL` first, from `UNDEFINED` when `first`, else keeping its contents), then waits.
fn run(img: &Img, first: bool, body: impl FnOnce(vk::CommandBuffer)) {
    let c = ctx();
    unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
        let to_general = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .old_layout(if first { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL })
            .new_layout(vk::ImageLayout::GENERAL)
            .image(img.image)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: LAYERS })];
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_general));
        body(cb);
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&host));
        c.device.end_command_buffer(cb).expect("end");
        let cbs = [cb];
        let queue = c.queue.lock();
        c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
        c.device.queue_wait_idle(*queue).expect("wait");
        drop(queue);
        c.device.destroy_command_pool(pool, None);
    }
}

/// The jobs of the layers `layers` over the planes at `addr_of(layer)`.
fn jobs(img: &Img, samples: u32, elem_log2: u32, layers: &[u32], addr_of: impl Fn(u32) -> u64) -> Vec<Job> {
    let stride = msaaimg::plane_stride(W, H, elem_log2);
    layers.iter().map(|&layer| Job { view: img.view, addr: addr_of(layer), width: W, height: H, frags: samples, elem_log2, layer, stride }).collect()
}

/// One (samples, element size): store, load, compare. Returns false when the device does not list the shape (nothing was run).
fn one(samples: u32, bytes: u32) -> bool {
    let c = ctx();
    let format = format_of(bytes);
    let elem_log2 = bytes.trailing_zeros();
    let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features;
    let attach = features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    let uint = msaaimg::uint_format(bytes).is_some();
    let shape = match msaaimg::shape(samples, false, false, attach, c.storage_image_multisample, uint, |u, f| msaaimg::sample_counts(format, u, f)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("devmsaa: {samples} samples, {bytes} byte elements: the device lists no such image ({e}); skipped");
            return false;
        }
    };
    if let Err(e) = shape.offer.contents {
        eprintln!("devmsaa: {samples} samples, {bytes} byte elements: the device lists the count without storing contents ({e}); skipped");
        return false;
    }
    if !msaaimg::available() {
        eprintln!("devmsaa: the kernels are unavailable on this device; skipped");
        return false;
    }
    let img = Img::new(format, samples, &shape).unwrap_or_else(|e| panic!("{samples} samples, {bytes} bytes: {e}"));
    let stride = msaaimg::plane_stride(W, H, elem_log2) as usize;
    let plane = (W * H) as usize * bytes as usize;
    let per_layer = stride * samples as usize;
    // Padding after the last plane too: one more stride keeps a sentinel after the data.
    let region = per_layer + 16;
    let input = Buf::new(region * LAYERS as usize, SENTINEL);
    let output = Buf::new(region * LAYERS as usize, SENTINEL);
    let mut want: Vec<Vec<u8>> = Vec::new();
    for layer in 0..LAYERS {
        let mut planes = vec![SENTINEL; region];
        for s in 0..samples as usize {
            planes[s * stride..s * stride + plane].copy_from_slice(&pattern(plane, u64::from(samples) * 1000 + u64::from(bytes) * 10 + u64::from(layer) + (s as u64) * 77));
        }
        input.write(layer as usize * region, &planes);
        want.push(planes);
    }
    // Store both layers, load both back.
    run(&img, true, |cb| {
        msaaimg::record(cb, &jobs(&img, samples, elem_log2, &[0, 1], |l| input.addr + l as u64 * region as u64), false).expect("store");
        msaaimg::record(cb, &jobs(&img, samples, elem_log2, &[0, 1], |l| output.addr + l as u64 * region as u64), true).expect("load");
    });
    compare(&output.read(), &want, samples, bytes, stride, plane, region, "first store");
    // Must change nothing: a second store into layer 0 (new bytes) leaves layer 1 as the first store made it.
    let mut second = vec![SENTINEL; region];
    for s in 0..samples as usize {
        second[s * stride..s * stride + plane].copy_from_slice(&pattern(plane, 99_000 + u64::from(samples) + (s as u64)));
    }
    input.write(0, &second);
    let output2 = Buf::new(region * LAYERS as usize, SENTINEL);
    run(&img, false, |cb| {
        msaaimg::record(cb, &jobs(&img, samples, elem_log2, &[0], |l| input.addr + l as u64 * region as u64), false).expect("store 0 again");
        msaaimg::record(cb, &jobs(&img, samples, elem_log2, &[0, 1], |l| output2.addr + l as u64 * region as u64), true).expect("load");
    });
    want[0] = second;
    compare(&output2.read(), &want, samples, bytes, stride, plane, region, "second store of layer 0");
    // The sample gather (`rdna::kernels::msaa_sample_gather`): layer 0's rectangle through the reversed map, layer 1's through the all zero map ("FMASK cleared
    // to 0"); every pixel outside the rectangles and every other layer's keeps its samples.
    // The gather needs only the multisampled storage feature the store and load kernels above ran on: it is available wherever they are.
    assert!(msaaimg::gather_available(), "the sample gather pipeline is not made on a device that ran the store and load kernels");
    let reversed: u32 = (0..samples).map(|i| (samples - 1 - i) << (4 * i)).sum();
    // Layer 1's case is one lane of the 2 by 2 quads of FMASK byte elements (covcb2m4): every second pixel of every second row (`step` 2), 15 by 8 of them from (1, 1).
    let cases = [(0u32, reversed, (5u32, 3u32, 20u32, 10u32), 1u32), (1, 0, (1, 1, 15, 8), 2)];
    let gather_jobs: Vec<msaaimg::GatherStep> = cases.iter().map(|&(layer, map, (x, y, w, h), step)| msaaimg::GatherStep::Rect(msaaimg::GatherJob { x, y, width: w, height: h, layer, frags: samples, map, step })).collect();
    let output3 = Buf::new(region * LAYERS as usize, SENTINEL);
    run(&img, false, |cb| {
        msaaimg::record_gather(cb, img.view, &gather_jobs).expect("gather");
        msaaimg::record(cb, &jobs(&img, samples, elem_log2, &[0, 1], |l| output3.addr + l as u64 * region as u64), true).expect("load");
    });
    let old = want.clone();
    for &(layer, map, (rx, ry, rw, rh), step) in &cases {
        for j in 0..rh {
            for i in 0..rw {
                let (x, y) = (rx + i * step, ry + j * step);
                for s in 0..samples {
                    let from = (map >> (4 * s)) & 0xF;
                    let at = (y * W + x) as usize * bytes as usize;
                    let (dst, src) = (s as usize * stride + at, from as usize * stride + at);
                    want[layer as usize][dst..dst + bytes as usize].copy_from_slice(&old[layer as usize][src..src + bytes as usize]);
                }
            }
        }
    }
    compare(&output3.read(), &want, samples, bytes, stride, plane, region, "sample gather");
    // covcb2m5: the masked region form (`rdna::kernels::msaa_sample_gather_masked`): layer 1's bounding rectangle (4, 2) 20 by 10, a checker of 2 by 2 pixel cells (19 cells a row over the 37 pixel
    // picture) through the reversed map; the pixels of the other cells, the other layer and everything outside keep their samples.
    let (bx, by, bw, bh, cols) = (4u32, 2u32, 20u32, 10u32, W.div_ceil(2));
    let mut mask = vec![0u32; (cols * H.div_ceil(2)).div_ceil(32) as usize];
    for cy in 0..H.div_ceil(2) {
        for cx in 0..cols {
            if (cx + cy) % 2 == 0 {
                let bit = (cy * cols + cx) as usize;
                mask[bit >> 5] |= 1 << (bit & 31);
            }
        }
    }
    let mask_buf = Buf::with_usage(mask.len() * 4, 0, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST);
    let masked = msaaimg::GatherStep::Masked(msaaimg::MaskedJob {
        job: msaaimg::GatherJob { x: bx, y: by, width: bw, height: bh, layer: 1, frags: samples, map: reversed, step: 1 },
        cell_w_log2: 1, cell_h_log2: 1, cols, mask, buffer: mask_buf.buf,
    });
    let output4 = Buf::new(region * LAYERS as usize, SENTINEL);
    run(&img, false, |cb| {
        msaaimg::record_gather(cb, img.view, &[masked]).expect("masked gather");
        msaaimg::record(cb, &jobs(&img, samples, elem_log2, &[0, 1], |l| output4.addr + l as u64 * region as u64), true).expect("load");
    });
    let old = want.clone();
    for y in by..by + bh {
        for x in bx..bx + bw {
            if ((x >> 1) + (y >> 1)) % 2 != 0 {
                continue;
            }
            for s in 0..samples {
                let from = (reversed >> (4 * s)) & 0xF;
                let at = (y * W + x) as usize * bytes as usize;
                let (dst, src) = (s as usize * stride + at, from as usize * stride + at);
                want[1][dst..dst + bytes as usize].copy_from_slice(&old[1][src..src + bytes as usize]);
            }
        }
    }
    compare(&output4.read(), &want, samples, bytes, stride, plane, region, "masked sample gather");
    true
}

#[allow(clippy::too_many_arguments)]
fn compare(got: &[u8], want: &[Vec<u8>], samples: u32, bytes: u32, stride: usize, plane: usize, region: usize, what: &str) {
    for (layer, w) in want.iter().enumerate() {
        let g = &got[layer * region..(layer + 1) * region];
        for s in 0..samples as usize {
            let (a, b) = (s * stride, s * stride + plane);
            if let Some(i) = g[a..b].iter().zip(&w[a..b]).position(|(x, y)| x != y) {
                let texel = i / bytes as usize;
                panic!("{what}: {samples} samples, {bytes} byte elements: layer {layer} sample {s} pixel ({}, {}) byte {} differs: got {:#04x}, want {:#04x}", texel % W as usize, texel / W as usize, i % bytes as usize, g[a + i], w[a + i]);
            }
            // The stride's padding after the plane is no fragment: the load kernel never writes it.
            assert!(g[b..a + stride].iter().all(|x| *x == SENTINEL), "{what}: {samples} samples, {bytes} byte elements: layer {layer}: the padding after sample {s}'s plane was written");
        }
        assert!(g[samples as usize * stride..].iter().all(|x| *x == SENTINEL), "{what}: layer {layer}: bytes past the last plane were written");
    }
}

/// Every sample count and element size the device lists, with the validation layer on and silent.
#[test]
#[ignore = "needs the device"]
fn the_msaa_image_kernels_move_every_byte_of_every_sample_on_the_device_with_no_validation_error() {
    assert!(std::env::var_os("DS_VK_VALIDATION").is_some(), "run with DS_VK_VALIDATION=1 and VK_ADD_LAYER_PATH set to the validation layer's folder: the zero-error claim needs the layer");
    init().unwrap();
    let errors_before = crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed);
    let mut ran = Vec::new();
    for samples in [2u32, 4, 8] {
        for bytes in [1u32, 2, 4, 8, 16] {
            if one(samples, bytes) {
                ran.push((samples, bytes));
            }
        }
    }
    ctx().wait_idle();
    eprintln!("devmsaa: ran {} of 15 (samples, bytes): {ran:?}", ran.len());
    assert_eq!(crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed), errors_before, "the validation layer reported an error (see the log above)");
    // A device that lists none of them is not a pass: the claim is of the kernels running.
    assert!(!ran.is_empty(), "the device lists no multisampled storage image of any shape; nothing was proven");
}
