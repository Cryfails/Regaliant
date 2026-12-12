//! Device test of the third handoff pass (fixm6alias3m): the cost, measured, of one served handoff of a 1920x1080 layer on the device the machine
//! has, and the proof that the bytes arrive. Needs a device and is `#[ignore]`d like the other device tests
//! (`cargo test ... devalias3m -- --ignored --test-threads=1 --nocapture`, small, no game boot). It prints the device's name (a measurement label, never
//! a decision) and the microseconds of each step as the device's timestamps (`vkCmdWriteTimestamp2`, the device's `timestampPeriod`).
//!
//! 1. ALIAS-12M, a 4-sample RGBA16F layer: the partner is refilled from guest bytes (the plane detile of each sample, then the multisample store) and
//!    the writer is written back (the multisample load, then the tile of each sample): the guest bytes of the round trip are the original's
//!    at every element (compared as the CPU detile of the two guest buffers).
//! 2. ALIAS-12R, a repacked 10_10_10_2 layer: the detile with the rotate bit is the CPU detile (which rotates), and the tile with it puts the
//!    guest's own bytes back, byte for byte.
//!
//! A device without multisampled storage images or without buffer addresses is skipped with the reason printed, and `gpu_cost_not_measured` is the
//! named line; it is not a pass of the combination.

use super::super::msaaimg::{self, Job};
use super::super::super::detile::{NativeLayout, SurfaceDesc};
use super::super::super::gpudetile;
use crate::gpu::vk::{ctx, init};
use ash::vk;

const W: u32 = 1920;
const H: u32 = 1080;

struct Buf {
    buf: vk::Buffer,
    ptr: *mut u8,
    addr: u64,
}

fn host(size: usize) -> Buf {
    let c = ctx();
    let (buf, _mem, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::STORAGE_BUFFER).expect("host buffer");
    unsafe { std::ptr::write_bytes(ptr, 0, size) };
    Buf { buf, ptr, addr: c.buffer_address(buf) }
}

fn pattern(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 24) as u8 }).collect()
}

/// Records `body` between two timestamps and runs it; returns the microseconds between them.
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

/// ALIAS-12R: one repacked layer, detile with the rotate bit equals the CPU detile, tile puts the guest's bytes back.
fn repacked() {
    let c = ctx();
    let d = SurfaceDesc { sw_mode: 27, format: 44, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let l = NativeLayout::for_game(&d).expect("layout");
    assert!(l.repack);
    let ss = l.slice_size as usize;
    let guest = pattern(ss, 7);
    let (src, tight_buf, back) = (host(ss + 64), host(ss + 64), host(ss + 64));
    unsafe { std::ptr::copy_nonoverlapping(guest.as_ptr(), src.ptr, ss) };
    let words = l.device_words(0, 0, 0, l.slice_size).expect("words");
    assert_eq!(words[6] & rdna::kernels::DETILE_NATIVE_ROTATE, rdna::kernels::DETILE_NATIVE_ROTATE);
    let us = timed(2, |cb, stamp| {
        gpudetile::record(cb, &[gpudetile::Job { src: src.addr, dst: tight_buf.addr, words }]).expect("detile");
        stamp(cb, 1);
        gpudetile::record_tile(cb, &[gpudetile::Job { src: tight_buf.addr, dst: back.addr, words }]).expect("tile");
        stamp(cb, 2);
    });
    let want = l.detile_mip(&guest, 0, 0);
    let got = unsafe { std::slice::from_raw_parts(tight_buf.ptr, want.len()) };
    assert!(got == &want[..], "repacked detile differs from the CPU's at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
    let mut cpu_back = vec![0u8; ss];
    l.tile_mip(&want, 0, 0, &mut cpu_back).unwrap();
    let got = unsafe { std::slice::from_raw_parts(back.ptr, ss) };
    assert!(got == &cpu_back[..], "repacked tile differs from the CPU's at byte {:?}", got.iter().zip(&cpu_back).position(|(a, b)| a != b));
    eprintln!("devalias3m: device {}: repacked 10_10_10_2 {W}x{H} layer ({} MB): detile {:.0} us, tile {:.0} us (the unrepacked kernels cost the same: 2 ALU ops per dword)", device_name(), ss >> 20, us[0], us[1]);
    let _ = c;
}

/// ALIAS-12M: one 4-sample RGBA16F layer, refilled and written back.
fn multisampled() -> bool {
    let c = ctx();
    let samples = 4u32;
    let format = vk::Format::R16G16B16A16_SFLOAT;
    let features = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features;
    let attach = features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    let uint = msaaimg::uint_format(8).is_some();
    let shape = match msaaimg::shape(samples, false, false, attach, c.storage_image_multisample, uint, |u, f| msaaimg::sample_counts(format, u, f)) {
        Ok(s) if s.offer.contents.is_ok() => s,
        other => {
            eprintln!("devalias3m: gpu_cost_not_measured: the device lists no 4-sample RGBA16F storage image ({:?}); skipped", other.err());
            return false;
        }
    };
    if !msaaimg::available() || !gpudetile::available() || !gpudetile::tile_available() {
        eprintln!("devalias3m: gpu_cost_not_measured: the kernels are unavailable on this device; skipped");
        return false;
    }
    let d = SurfaceDesc { sw_mode: 27, format: 64, width: W, height: H, levels: 1, slices: 1, linear_pitch: None };
    let l = NativeLayout::for_game_msaa(&d, samples).expect("msaa layout");
    let ms = l.msaa.as_deref().expect("msaa");
    let ss = l.slice_size as usize;
    let stride = msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2);
    let layer_bytes = stride * u64::from(samples);
    let guest = pattern(ss, 11);
    let (src, back) = (host(ss + 64), host(ss + 64));
    unsafe { std::ptr::copy_nonoverlapping(guest.as_ptr(), src.ptr, ss) };
    let (stage_buf, _m1, stage) = c.device_buffer_addressed(layer_bytes, vk::BufferUsageFlags::STORAGE_BUFFER).expect("device staging");
    let (stage2_buf, _m2, stage2) = c.device_buffer_addressed(layer_bytes, vk::BufferUsageFlags::STORAGE_BUFFER).expect("device staging 2");
    let _ = (stage_buf, stage2_buf);
    // The multisampled image with its storage view (one layer).
    let (image, view) = unsafe {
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
        (image, c.device.create_image_view(&vi, None).expect("view"))
    };
    let planes_in: Vec<gpudetile::Job> = (0..samples).map(|s| gpudetile::Job { src: src.addr, dst: stage + u64::from(s) * stride, words: ms.plane_words(s, 0, 0, l.slice_size).expect("words") }).collect();
    let tiles: Vec<gpudetile::Job> = (0..samples).map(|s| gpudetile::Job { src: stage2 + u64::from(s) * stride, dst: back.addr, words: ms.plane_words(s, 0, 0, l.slice_size).expect("words") }).collect();
    let job = |addr| Job { view, addr, width: W, height: H, frags: samples, elem_log2: ms.elem_log2, layer: 0, stride };
    let us = timed(2, |cb, stamp| unsafe {
        let to_general = [vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE).dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL).image(image)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })];
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&to_general));
        // The partner's refill: the planes detiled from the guest bytes, then stored in the image.
        gpudetile::record(cb, &planes_in).expect("plane detile");
        msaaimg::record(cb, &[job(stage)], false).expect("store");
        stamp(cb, 1);
        // The writer's write-back: the image's fragments loaded into planes, then tiled into the guest bytes.
        msaaimg::record(cb, &[job(stage2)], true).expect("load");
        gpudetile::record_tile(cb, &tiles).expect("plane tile");
        stamp(cb, 2);
    });
    // The guest bytes of the round trip are the original's at every element.
    let mut want = vec![0u8; ms.frags as usize * W as usize * H as usize * 8];
    ms.detile_slice_into(&guest, 0, &mut want);
    let mut got = vec![0u8; want.len()];
    ms.detile_slice_into(unsafe { std::slice::from_raw_parts(back.ptr, ss) }, 0, &mut got);
    assert!(got == want, "the multisampled round trip differs at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
    eprintln!("devalias3m: device {}: 4-sample RGBA16F {W}x{H} layer ({} MB of planes): refill (4 plane detiles + store) {:.0} us, write back (load + 4 plane tiles) {:.0} us", device_name(), layer_bytes >> 20, us[0], us[1]);
    unsafe {
        c.device.destroy_image_view(view, None);
        crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image);
    }
    true
}

#[test]
#[ignore = "needs the device"]
fn the_handoff_kernels_serve_a_multisampled_and_a_repacked_layer_on_the_device_with_a_measured_cost() {
    init().unwrap();
    repacked();
    multisampled();
    ctx().wait_idle();
}
