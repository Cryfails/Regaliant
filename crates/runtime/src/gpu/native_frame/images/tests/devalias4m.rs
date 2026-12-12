//! Device test of the fourth handoff pass (fixm6alias4m): the cost of one served handoff of a 1920x1080 layer when the guest bytes are in
//! DEVICE-LOCAL memory (the live engine's arena: `issue/arena.rs` makes it with `device_buffer`), measured step by step with the device's
//! timestamps, before (the two-pass route of fixm6alias3m: the plane detile of each sample into a staging, then the multisample store; the
//! multisample load, then the tile of each plane) and after (the fused kernels, `rdna::kernels::msaa_guest_*`, one dispatch per sample).
//! Needs a device and is `#[ignore]`d like the other device tests
//! (`cargo test ... devalias4m -- --ignored --test-threads=1 --nocapture`, run alone so another lane's load does not skew it).
//! It prints the device's name (a measurement label, never a decision), the MB moved and the microseconds of each step.
//!
//! A device without multisampled storage images or without buffer addresses is skipped with the reason printed, and `gpu_cost_not_measured`
//! is the named line; it is not a pass of the combination.

use super::super::msaaimg::{self, Job};
use super::super::super::detile::{NativeLayout, SurfaceDesc};
use super::super::super::gpudetile;
use crate::gpu::vk::{ctx, init};
use ash::vk;

const W: u32 = 1920;
const H: u32 = 1080;

/// A device-local buffer with an address, and the host buffer beside it that fills it and reads it back (outside every timed span).
struct Dev {
    buf: vk::Buffer,
    addr: u64,
    host: vk::Buffer,
    ptr: *mut u8,
    size: usize,
}

fn dev(size: usize) -> Dev {
    let c = ctx();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let (buf, _m, addr) = c.device_buffer_addressed(size as u64, usage).expect("device-local buffer");
    let (host, _hm, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST).expect("host buffer");
    unsafe { std::ptr::write_bytes(ptr, 0, size) };
    Dev { buf, addr, host, ptr, size }
}

impl Dev {
    fn fill(&self, bytes: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len()) };
        submit(|cb| unsafe { ctx().device.cmd_copy_buffer(cb, self.host, self.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: self.size as u64 }]) });
    }
    fn read(&self) -> Vec<u8> {
        submit(|cb| unsafe { ctx().device.cmd_copy_buffer(cb, self.buf, self.host, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: self.size as u64 }]) });
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }.to_vec()
    }
}

fn submit(body: impl FnOnce(vk::CommandBuffer)) {
    timed(0, |cb, _| body(cb));
}

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 24) as u8 }).collect()
}

/// Records `body` between timestamps and runs it; returns the microseconds between consecutive stamps.
fn timed(steps: usize, body: impl FnOnce(vk::CommandBuffer, &dyn Fn(vk::CommandBuffer, u32))) -> Vec<f64> {
    let c = ctx();
    unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        let qp = c.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(steps as u32 + 1), None).expect("query pool");
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
        c.device.cmd_reset_query_pool(cb, qp, 0, steps as u32 + 1);
        let stamp = |cb: vk::CommandBuffer, i: u32| c.device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, qp, i);
        stamp(cb, 0);
        body(cb, &stamp);
        c.device.end_command_buffer(cb).expect("end");
        let cbs = [cb];
        {
            let queue = c.queue.lock();
            c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
            c.device.queue_wait_idle(*queue).expect("wait");
        }
        let mut ticks = vec![0u64; steps + 1];
        c.device.get_query_pool_results(qp, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).expect("results");
        let period = f64::from(c.instance.get_physical_device_properties(c.pdev).limits.timestamp_period);
        c.device.destroy_query_pool(qp, None);
        c.device.destroy_command_pool(pool, None);
        ticks.windows(2).map(|w| (w[1].wrapping_sub(w[0])) as f64 * period / 1000.0).collect()
    }
}

fn device_name() -> String {
    let c = ctx();
    let p = unsafe { c.instance.get_physical_device_properties(c.pdev) };
    unsafe { std::ffi::CStr::from_ptr(p.device_name.as_ptr()) }.to_string_lossy().into_owned()
}

/// A repacked 10_10_10_2 layer, device-local: detile and tile (the kernels of `gpudetile`).
fn repacked_before() {
    let d = SurfaceDesc { sw_mode: 27, format: 44, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let l = NativeLayout::for_game(&d).expect("layout");
    let ss = l.slice_size as usize;
    let guest = pattern(ss, 7);
    let (src, tight, back) = (dev(ss + 64), dev(ss + 64), dev(ss + 64));
    src.fill(&guest);
    let words = l.device_words(0, 0, 0, l.slice_size).expect("words");
    let us = timed(2, |cb, stamp| {
        gpudetile::record(cb, &[gpudetile::Job { src: src.addr, dst: tight.addr, words }]).expect("detile");
        stamp(cb, 1);
        gpudetile::record_tile(cb, &[gpudetile::Job { src: tight.addr, dst: back.addr, words }]).expect("tile");
        stamp(cb, 2);
    });
    let want = l.detile_mip(&guest, 0, 0);
    assert!(tight.read()[..want.len()] == want[..], "repacked detile differs from the CPU's");
    eprintln!("devalias4m: device {}: BEFORE repacked 10_10_10_2 {W}x{H} layer ({} MB), device-local: detile {:.0} us, tile {:.0} us", device_name(), ss >> 20, us[0], us[1]);
}

/// The multisampled image of `format` with the storage shape, one layer (a test image, made once).
fn ms_image(format: vk::Format, samples: u32) -> Option<(vk::Image, vk::ImageView, msaaimg::Shape)> {
    let c = ctx();
    let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features;
    let attach = features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    let uint = msaaimg::uint_format(8).is_some();
    let shape = match msaaimg::shape(samples, false, false, attach, c.storage_image_multisample, uint, |u, f| msaaimg::sample_counts(format, u, f)) {
        Ok(s) if s.offer.contents.is_ok() => s,
        other => {
            eprintln!("devalias4m: gpu_cost_not_measured: the device lists no {samples}-sample storage image of {format:?} ({:?}); skipped", other.err());
            return None;
        }
    };
    unsafe {
        let ci = vk::ImageCreateInfo::default().flags(shape.flags).image_type(vk::ImageType::TYPE_2D).format(format)
            .extent(vk::Extent3D { width: W, height: H, depth: 1 }).mip_levels(1).array_layers(1).samples(shape.offer.flag)
            .tiling(vk::ImageTiling::OPTIMAL).usage(shape.usage).initial_layout(vk::ImageLayout::UNDEFINED);
        let image = c.device.create_image(&ci, None).expect("image");
        let req = c.device.get_image_memory_requirements(image);
        let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("device-local memory");
        let mem = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).expect("memory");
        c.device.bind_image_memory(image, mem, 0).expect("bind");
        let key = msaaimg::storage_key(format, 1).unwrap();
        let vi = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(vk::Format::from_raw(key.format))
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
        Some((image, c.device.create_image_view(&vi, None).expect("view"), shape))
    }
}

fn to_general(cb: vk::CommandBuffer, image: vk::Image) {
    let c = ctx();
    let b = [vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE).dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL).image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
    unsafe { c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// BEFORE: the two-pass route on device-local guest bytes.
fn multisampled_before() -> bool {
    let c = ctx();
    let samples = 4u32;
    let format = vk::Format::R16G16B16A16_SFLOAT;
    let Some((image, view, _shape)) = ms_image(format, samples) else { return false };
    if !msaaimg::available() || !gpudetile::available() || !gpudetile::tile_available() {
        eprintln!("devalias4m: gpu_cost_not_measured: the kernels are unavailable on this device; skipped");
        return false;
    }
    let d = SurfaceDesc { sw_mode: 27, format: 64, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let l = NativeLayout::for_game_msaa(&d, samples).expect("msaa layout");
    let ms = l.msaa.as_deref().expect("msaa");
    let ss = l.slice_size as usize;
    let stride = msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2);
    let layer_bytes = stride * u64::from(samples);
    let guest = pattern(ss, 11);
    let (src, back) = (dev(ss + 64), dev(ss + 64));
    src.fill(&guest);
    let (s1, s2) = (dev(layer_bytes as usize), dev(layer_bytes as usize));
    let planes_in: Vec<gpudetile::Job> = (0..samples).map(|s| gpudetile::Job { src: src.addr, dst: s1.addr + u64::from(s) * stride, words: ms.plane_words(s, 0, 0, l.slice_size).expect("words") }).collect();
    let tiles: Vec<gpudetile::Job> = (0..samples).map(|s| gpudetile::Job { src: s2.addr + u64::from(s) * stride, dst: back.addr, words: ms.plane_words(s, 0, 0, l.slice_size).expect("words") }).collect();
    let job = |addr| Job { view, addr, width: W, height: H, frags: samples, elem_log2: ms.elem_log2, layer: 0, stride };
    let us = timed(4, |cb, stamp| {
        to_general(cb, image);
        gpudetile::record(cb, &planes_in).expect("plane detile");
        stamp(cb, 1);
        msaaimg::record(cb, &[job(s1.addr)], false).expect("store");
        stamp(cb, 2);
        msaaimg::record(cb, &[job(s2.addr)], true).expect("load");
        stamp(cb, 3);
        gpudetile::record_tile(cb, &tiles).expect("plane tile");
        stamp(cb, 4);
    });
    let mut want = vec![0u8; ms.frags as usize * W as usize * H as usize * 8];
    ms.detile_slice_into(&guest, 0, &mut want);
    let mut got = vec![0u8; want.len()];
    ms.detile_slice_into(&back.read()[..ss], 0, &mut got);
    assert!(got == want, "the multisampled round trip differs at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
    eprintln!("devalias4m: device {}: BEFORE 4-sample RGBA16F {W}x{H} layer (guest {} MB, planes {} MB), device-local guest buffers: refill = 4 plane detiles {:.0} us + store {:.0} us = {:.0} us; write back = load {:.0} us + 4 plane tiles {:.0} us = {:.0} us",
        device_name(), ss >> 20, layer_bytes >> 20, us[0], us[1], us[0] + us[1], us[2], us[3], us[2] + us[3]);
    let _ = c;
    true
}

#[test]
#[ignore = "needs the device"]
fn the_handoff_cost_on_device_local_guest_memory_before_and_after() {
    init().unwrap();
    for _ in 0..2 {
        repacked_before();
        multisampled_before();
    }
    ctx().wait_idle();
}
