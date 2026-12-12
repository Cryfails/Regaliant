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
use super::super::super::detile::{MsaaLayout, NativeLayout, SurfaceDesc};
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

/// `body` timed `REPS` times: the fastest and the median microseconds of every step (the device is shared with other work, so one run is not a measurement).
const REPS: usize = 9;
fn timed_best(steps: usize, body: impl Fn(vk::CommandBuffer, &dyn Fn(vk::CommandBuffer, u32))) -> Vec<f64> {
    let runs: Vec<Vec<f64>> = (0..REPS).map(|_| timed(steps, &body)).collect();
    // The median of the same runs, step by step, is printed beside the fastest (the line of the result that follows gives the fastest).
    let median: Vec<String> = (0..steps).map(|i| {
        let mut v: Vec<f64> = runs.iter().map(|r| r[i]).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        format!("{:.0}", v[v.len() / 2])
    }).collect();
    eprintln!("devalias4m (median of {REPS}): per step, us: {}", median.join(", "));
    (0..steps).map(|i| runs.iter().map(|r| r[i]).fold(f64::MAX, f64::min)).collect()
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
    let us = timed_best(2, |cb, stamp| {
        gpudetile::record(cb, &[gpudetile::Job { src: src.addr, dst: tight.addr, words }]).expect("detile");
        stamp(cb, 1);
        gpudetile::record_tile(cb, &[gpudetile::Job { src: tight.addr, dst: back.addr, words }]).expect("tile");
        stamp(cb, 2);
    });
    let want = l.detile_mip(&guest, 0, 0);
    assert!(tight.read()[..want.len()] == want[..], "repacked detile differs from the CPU's");
    eprintln!("devalias4m (fastest of {REPS}): device {}: BEFORE repacked 10_10_10_2 {W}x{H} layer ({} MB), device-local: detile {:.0} us, tile {:.0} us", device_name(), ss >> 20, us[0], us[1]);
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
            eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: the device lists no {samples}-sample storage image of {format:?} ({:?}); skipped", other.err());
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
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: the kernels are unavailable on this device; skipped");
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
    let us = timed_best(4, |cb, stamp| {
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
    if got != want {
        eprintln!("devalias4m: MISMATCH before: the multisampled round trip differs at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
        MISMATCH.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    eprintln!("devalias4m (fastest of {REPS}): device {}: BEFORE 4-sample RGBA16F {W}x{H} layer (guest {} MB, planes {} MB), device-local guest buffers: refill = 4 plane detiles {:.0} us + store {:.0} us = {:.0} us; write back = load {:.0} us + 4 plane tiles {:.0} us = {:.0} us",
        device_name(), ss >> 20, layer_bytes >> 20, us[0], us[1], us[0] + us[1], us[2], us[3], us[2] + us[3]);
    let _ = c;
    true
}

fn barrier(cb: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, old: vk::ImageLayout, new: vk::ImageLayout) {
    let c = ctx();
    let all = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    let b = [vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(all)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(all).old_layout(old).new_layout(new).image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
    unsafe { c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// The fused kernels' jobs: one a layer, every sample of an element in one invocation.
fn guest_jobs(view: vk::ImageView, addr: u64, ms: &MsaaLayout, size: u64) -> Vec<msaaimg::GuestJob> {
    vec![msaaimg::GuestJob { view, addr, words: ms.plane_words_all(0, 0, size).expect("words"), layer: 0, sample: 0 }]
}

/// A round trip that came back different is remembered (the numbers of the other routes are still printed) and fails the test at its end.
static MISMATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn compare(ms: &MsaaLayout, guest: &[u8], back: &[u8], what: &str) {
    let e = 1usize << ms.elem_log2;
    let mut want = vec![0u8; ms.frags as usize * W as usize * H as usize * e];
    ms.detile_slice_into(guest, 0, &mut want);
    let mut got = vec![0u8; want.len()];
    ms.detile_slice_into(back, 0, &mut got);
    if got != want {
        eprintln!("devalias4m: MISMATCH {what}: the multisampled round trip differs at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
        MISMATCH.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// AFTER: the fused kernels on the same buffers and the same image, one dispatch per sample. The refill is the guest bytes into the image, the write back
/// the image into a second guest buffer (compared with the first through the CPU's own detile: padding bytes the layout holds no texel in are not written).
fn multisampled_after() {
    let samples = 4u32;
    let format = vk::Format::R16G16B16A16_SFLOAT;
    let Some((image, view, _shape)) = ms_image(format, samples) else { return };
    if !msaaimg::guest_available(msaaimg::Dir::Store) || !msaaimg::guest_available(msaaimg::Dir::Load) {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: the fused kernels are unavailable on this device; skipped");
        return;
    }
    let d = SurfaceDesc { sw_mode: 27, format: 64, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let l = NativeLayout::for_game_msaa(&d, samples).expect("msaa layout");
    let ms = l.msaa.as_deref().expect("msaa");
    let ss = l.slice_size as usize;
    let guest = pattern(ss, 11);
    let (src, back) = (dev(ss + 64), dev(ss + 64));
    src.fill(&guest);
    let store = guest_jobs(view, src.addr, ms, l.slice_size);
    let load = guest_jobs(view, back.addr, ms, l.slice_size);
    let us = timed_best(2, |cb, stamp| {
        to_general(cb, image);
        msaaimg::record_guest(cb, &store, msaaimg::Dir::Store).expect("fused store");
        stamp(cb, 1);
        msaaimg::record_guest(cb, &load, msaaimg::Dir::Load).expect("fused load");
        stamp(cb, 2);
    });
    compare(ms, &guest, &back.read()[..ss], "fused");
    eprintln!("devalias4m (fastest of {REPS}): device {}: AFTER 4-sample RGBA16F {W}x{H} layer, device-local guest buffers, fused kernels: refill {:.0} us, write back {:.0} us", device_name(), us[0], us[1]);
}

/// The attachment fallback forced on a device that has the storage feature: an image with a colour attachment use and the mutable format and no storage use, written by
/// the sample-masked pass and read by the fetch kernel (what a device without `shaderStorageImageMultisample` runs).
fn attachment_after() {
    use super::super::msaaattach;
    let c = ctx();
    let samples = 4u32;
    let format = vk::Format::R16G16B16A16_SFLOAT;
    let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features;
    if !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) || !msaaattach::available() || !msaaimg::guest_available(msaaimg::Dir::Fetch) {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: attachment route (no attachment feature, or the attachment kernels are unavailable)");
        return;
    }
    let usage = msaaimg::usage_ms(false, true, false);
    let flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
    let counts = msaaimg::sample_counts(format, usage, flags);
    let Some(flag) = msaaimg::count_flag(samples).filter(|f| counts.contains(*f)) else {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: the device lists no {samples}-sample attachment image of {format:?}");
        return;
    };
    let key = msaaimg::storage_key(format, 1).unwrap();
    let uint = vk::Format::from_raw(key.format);
    let (image, color_view, sampled_view) = unsafe {
        let ci = vk::ImageCreateInfo::default().flags(flags).image_type(vk::ImageType::TYPE_2D).format(format)
            .extent(vk::Extent3D { width: W, height: H, depth: 1 }).mip_levels(1).array_layers(1).samples(flag)
            .tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED);
        let image = c.device.create_image(&ci, None).expect("image");
        let req = c.device.get_image_memory_requirements(image);
        let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("device-local memory");
        let mem = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).expect("memory");
        c.device.bind_image_memory(image, mem, 0).expect("bind");
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let view = |usage: vk::ImageUsageFlags| {
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(usage);
            c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(uint)
                .subresource_range(range).push_next(&mut u), None).expect("view")
        };
        (image, view(vk::ImageUsageFlags::COLOR_ATTACHMENT), view(vk::ImageUsageFlags::SAMPLED))
    };
    let d = SurfaceDesc { sw_mode: 27, format: 64, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let l = NativeLayout::for_game_msaa(&d, samples).expect("msaa layout");
    let ms = l.msaa.as_deref().expect("msaa");
    let ss = l.slice_size as usize;
    let guest = pattern(ss, 11);
    let (src, back) = (dev(ss + 64), dev(ss + 64));
    src.fill(&guest);
    let job = msaaattach::AttachJob { view: color_view, format: uint, samples, width: W, height: H, addr: src.addr, step: 0,
        words: (0..samples).map(|s| ms.plane_words(s, 0, 0, l.slice_size).expect("words")).collect() };
    let load = guest_jobs(sampled_view, back.addr, ms, l.slice_size);
    let us = timed_best(2, |cb, stamp| {
        barrier(cb, image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        msaaattach::record_store(cb, std::slice::from_ref(&job)).expect("attachment pass");
        stamp(cb, 1);
        barrier(cb, image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::GENERAL);
        msaaimg::record_guest(cb, &load, msaaimg::Dir::Fetch).expect("fetch");
        stamp(cb, 2);
    });
    compare(ms, &guest, &back.read()[..ss], "attachment");
    eprintln!("devalias4m (fastest of {REPS}): device {}: AFTER 4-sample RGBA16F {W}x{H} layer, attachment route (sample-masked pass, fetch): refill {:.0} us, write back {:.0} us, bytes identical", device_name(), us[0], us[1]);
}

/// The depth route (ALIAS-12D) on a device that reports the bitwise depth copy: guest bytes into an R32_UINT scratch (fused store), `vkCmdCopyImage` scratch to a D32
/// image of the same extent and samples, the copy back, and the fused load into a second guest buffer; the bytes must come back identical. Where the report does not
/// list the copy, the named `gpu_cost_not_measured` line.
fn depth_after() {
    let c = ctx();
    let samples = 4u32;
    if !crate::gpu::offer::shader_current().is_some_and(|o| o.report.depth_color_copy()) {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: depth_color_copy (the device does not report the bitwise depth/colour copy)");
        return;
    }
    let d = SurfaceDesc { sw_mode: 27, format: 56, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let Ok(l) = NativeLayout::for_game_msaa(&d, samples) else {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: depth_color_copy (no multisample layout for the D32 test surface)");
        return;
    };
    let ms = l.msaa.as_deref().expect("msaa");
    let ss = l.slice_size as usize;
    let copies = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
    let (uflags, dflags) = (vk::ImageUsageFlags::STORAGE | copies, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | copies);
    let (cs, ds) = (msaaimg::sample_counts(vk::Format::R32_UINT, uflags, vk::ImageCreateFlags::empty()), msaaimg::sample_counts(vk::Format::D32_SFLOAT, dflags, vk::ImageCreateFlags::empty()));
    let Some(flag) = msaaimg::count_flag(samples).filter(|f| cs.contains(*f) && ds.contains(*f)) else {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: depth_color_copy (the device lists no {samples}-sample R32_UINT storage or D32 image)");
        return;
    };
    let make = |format: vk::Format, usage: vk::ImageUsageFlags| unsafe {
        let ci = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(format).extent(vk::Extent3D { width: W, height: H, depth: 1 })
            .mip_levels(1).array_layers(1).samples(flag).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED);
        let image = c.device.create_image(&ci, None).expect("image");
        let req = c.device.get_image_memory_requirements(image);
        let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("device-local memory");
        let mem = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).expect("memory");
        c.device.bind_image_memory(image, mem, 0).expect("bind");
        image
    };
    let (scratch, depth) = (make(vk::Format::R32_UINT, uflags), make(vk::Format::D32_SFLOAT, dflags));
    let view = unsafe {
        c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(scratch).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(vk::Format::R32_UINT)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }), None).expect("view")
    };
    // Depth values in [0,1] (the engine proves the range before a D32 refill; this is a byte test of the copy).
    let mut guest = vec![0u8; ss];
    let planes = pattern(ss, 5);
    for (i, ch) in guest.chunks_exact_mut(4).enumerate() {
        let v = f32::from(planes[i % planes.len()]) / 255.0;
        ch.copy_from_slice(&v.to_le_bytes());
    }
    let (src, back) = (dev(ss + 64), dev(ss + 64));
    src.fill(&guest);
    let store = guest_jobs(view, src.addr, ms, l.slice_size);
    let load = guest_jobs(view, back.addr, ms, l.slice_size);
    let region = |sa: vk::ImageAspectFlags, da: vk::ImageAspectFlags| vk::ImageCopy::default()
        .src_subresource(vk::ImageSubresourceLayers::default().aspect_mask(sa).layer_count(1)).dst_subresource(vk::ImageSubresourceLayers::default().aspect_mask(da).layer_count(1))
        .extent(vk::Extent3D { width: W, height: H, depth: 1 });
    let (col, dep) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH);
    let us = timed_best(4, |cb, stamp| {
        barrier(cb, scratch, col, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        msaaimg::record_guest(cb, &store, msaaimg::Dir::Store).expect("fused store");
        stamp(cb, 1);
        barrier(cb, scratch, col, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        barrier(cb, depth, dep, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        unsafe { c.device.cmd_copy_image(cb, scratch, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, depth, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region(col, dep)]) };
        stamp(cb, 2);
        barrier(cb, depth, dep, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        barrier(cb, scratch, col, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        unsafe { c.device.cmd_copy_image(cb, depth, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, scratch, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region(dep, col)]) };
        stamp(cb, 3);
        barrier(cb, scratch, col, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
        msaaimg::record_guest(cb, &load, msaaimg::Dir::Load).expect("fused load");
        stamp(cb, 4);
    });
    compare(ms, &guest, &back.read()[..ss], "depth");
    eprintln!("devalias4m (fastest of {REPS}): device {}: AFTER 4-sample D32 {W}x{H} layer, depth route: refill = fused store {:.0} us + copy to depth {:.0} us; write back = copy from depth {:.0} us + fused load {:.0} us, bytes identical",
        device_name(), us[0], us[1], us[2], us[3]);
}

/// fixm6alias5m, the rotate bit of a repacked 10_10_10_2 multisampled surface on the device: the fused store with the repacked layout's words (the rotate bit) puts into the
/// image what the CPU detile of that layout puts into its planes (read back through the plain layout's load: the texels as the image holds them), and the fused load with
/// the same words takes them back to the guest's own bytes.
fn repacked_msaa_after() {
    let samples = 4u32;
    let Some((image, view, _shape)) = ms_image(vk::Format::A2B10G10R10_UNORM_PACK32, samples) else { return };
    if !msaaimg::guest_available(msaaimg::Dir::Store) || !msaaimg::guest_available(msaaimg::Dir::Load) {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: the fused kernels are unavailable on this device; skipped");
        return;
    }
    let d = SurfaceDesc { sw_mode: 27, format: 44, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let repacked = MsaaLayout::for_game(&d, samples).expect("repacked msaa layout");
    let plain = MsaaLayout::for_game(&SurfaceDesc { format: 56, ..d }, samples).expect("plain msaa layout");
    assert!(repacked.repack && !plain.repack);
    let ss = plain.slice_size as usize;
    let guest = pattern(ss, 21);
    let (src, as_held, back) = (dev(ss + 64), dev(ss + 64), dev(ss + 64));
    src.fill(&guest);
    let store = guest_jobs(view, src.addr, &repacked, plain.slice_size);
    let held = guest_jobs(view, as_held.addr, &plain, plain.slice_size);
    let load = guest_jobs(view, back.addr, &repacked, plain.slice_size);
    let us = timed_best(3, |cb, stamp| {
        to_general(cb, image);
        msaaimg::record_guest(cb, &store, msaaimg::Dir::Store).expect("fused store, repacked");
        stamp(cb, 1);
        msaaimg::record_guest(cb, &held, msaaimg::Dir::Load).expect("plain load of the held texels");
        msaaimg::record_guest(cb, &load, msaaimg::Dir::Load).expect("fused load, repacked");
        stamp(cb, 3);
    });
    // The texels the image holds are the CPU detile's planes of the repacked layout (rotated right by two bits), element by element.
    let n = samples as usize * W as usize * H as usize * 4;
    let (mut cpu, mut held_planes) = (vec![0u8; n], vec![0u8; n]);
    repacked.detile_slice_into(&guest, 0, &mut cpu);
    plain.detile_slice_into(&as_held.read()[..ss], 0, &mut held_planes);
    if cpu != held_planes {
        eprintln!("devalias4m: MISMATCH repacked: the image holds different texels from the CPU detile's, first at byte {:?}", cpu.iter().zip(&held_planes).position(|(a, b)| a != b));
        MISMATCH.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    compare(&repacked, &guest, &back.read()[..ss], "repacked round trip");
    eprintln!("devalias4m (fastest of {REPS}): device {}: AFTER 4-sample 10_10_10_2 {W}x{H} layer, fused kernels with the rotate bit: refill {:.0} us, plain read back plus write back {:.0} us, bytes identical to the CPU detile", device_name(), us[0], us[1]);
}

/// fixm6alias5m, the stencil aspect of a multisampled depth-stencil image: the guest's stencil bytes (one byte an element, the stencil plane's own layout) into an
/// `R8_UINT` scratch by the fused store, `vkCmdCopyImage` colour to the STENCIL aspect (VK_KHR_maintenance8), the copy back and the fused load: the guest bytes come back identical.
fn stencil_after() {
    let c = ctx();
    let samples = 4u32;
    if !crate::gpu::offer::shader_current().is_some_and(|o| o.report.depth_color_copy()) {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: stencil route: depth_color_copy (the device does not report the bitwise depth/colour copy)");
        return;
    }
    let d = SurfaceDesc { sw_mode: 27, format: 1, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let Ok(l) = NativeLayout::for_game_msaa(&d, samples) else {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: stencil route: no multisample layout for the stencil test surface");
        return;
    };
    let ms = l.msaa.as_deref().expect("msaa");
    let ss = l.slice_size as usize;
    let copies = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
    let (uflags, dflags) = (vk::ImageUsageFlags::STORAGE | copies, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | copies);
    let (cs, ds) = (msaaimg::sample_counts(vk::Format::R8_UINT, uflags, vk::ImageCreateFlags::empty()), msaaimg::sample_counts(vk::Format::D32_SFLOAT_S8_UINT, dflags, vk::ImageCreateFlags::empty()));
    let Some(flag) = msaaimg::count_flag(samples).filter(|f| cs.contains(*f) && ds.contains(*f)) else {
        eprintln!("devalias4m (fastest of {REPS}): gpu_cost_not_measured: stencil route: the device lists no {samples}-sample R8_UINT storage or D32S8 image");
        return;
    };
    let make = |format: vk::Format, usage: vk::ImageUsageFlags| unsafe {
        let ci = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(format).extent(vk::Extent3D { width: W, height: H, depth: 1 })
            .mip_levels(1).array_layers(1).samples(flag).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED);
        let image = c.device.create_image(&ci, None).expect("image");
        let req = c.device.get_image_memory_requirements(image);
        let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("device-local memory");
        let mem = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).expect("memory");
        c.device.bind_image_memory(image, mem, 0).expect("bind");
        image
    };
    let (scratch, image) = (make(vk::Format::R8_UINT, uflags), make(vk::Format::D32_SFLOAT_S8_UINT, dflags));
    let view = unsafe {
        c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(scratch).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(vk::Format::R8_UINT)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }), None).expect("view")
    };
    let guest = pattern(ss, 31);
    let (src, back) = (dev(ss + 64), dev(ss + 64));
    src.fill(&guest);
    let store = guest_jobs(view, src.addr, ms, l.slice_size);
    let load = guest_jobs(view, back.addr, ms, l.slice_size);
    let region = |sa: vk::ImageAspectFlags, da: vk::ImageAspectFlags| vk::ImageCopy::default()
        .src_subresource(vk::ImageSubresourceLayers::default().aspect_mask(sa).layer_count(1)).dst_subresource(vk::ImageSubresourceLayers::default().aspect_mask(da).layer_count(1))
        .extent(vk::Extent3D { width: W, height: H, depth: 1 });
    let (col, st, both) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::STENCIL, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    let us = timed_best(4, |cb, stamp| {
        barrier(cb, scratch, col, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        msaaimg::record_guest(cb, &store, msaaimg::Dir::Store).expect("fused store");
        stamp(cb, 1);
        barrier(cb, scratch, col, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        barrier(cb, image, both, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        unsafe { c.device.cmd_copy_image(cb, scratch, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region(col, st)]) };
        stamp(cb, 2);
        barrier(cb, image, both, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        barrier(cb, scratch, col, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        unsafe { c.device.cmd_copy_image(cb, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, scratch, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region(st, col)]) };
        stamp(cb, 3);
        barrier(cb, scratch, col, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
        msaaimg::record_guest(cb, &load, msaaimg::Dir::Load).expect("fused load");
        stamp(cb, 4);
    });
    compare(ms, &guest, &back.read()[..ss], "stencil");
    eprintln!("devalias4m (fastest of {REPS}): device {}: AFTER 4-sample D32S8 stencil {W}x{H} layer, stencil route: refill = fused store {:.0} us + copy to stencil {:.0} us; write back = copy from stencil {:.0} us + fused load {:.0} us, bytes identical",
        device_name(), us[0], us[1], us[2], us[3]);
}

#[test]
#[ignore = "needs the device"]
fn the_handoff_cost_on_device_local_guest_memory_before_and_after() {
    init().unwrap();
    for round in 0..2 {
        // The video memory the whole machine holds (other lanes' work counts against this device's budget): a figure far above the first round's is contention, not the kernels.
        eprintln!("devalias4m: round {round}: {}", ctx().heap_report());
        repacked_before();
        multisampled_before();
        multisampled_after();
        attachment_after();
        depth_after();
        repacked_msaa_after();
        stencil_after();
    }
    ctx().wait_idle();
    assert!(!MISMATCH.load(std::sync::atomic::Ordering::Relaxed), "a multisampled round trip came back different (see the MISMATCH lines)");
}
