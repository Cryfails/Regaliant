//! The args job (`rdna::kernels::JOB_ARGS`, the body `args_body`) against a record of an indirect draw with a count of 0 or an instance count of 0:
//! the record passes the kernel unchanged and names no failure (no ring hole). Vulkan draws nothing for a `VkDrawIndirectCommand` or a
//! `VkDrawIndexedIndirectCommand` whose vertex or index count, or whose instance count, is 0 (the rule the engine relies on, DRAW rows of the
//! owner's list: "an indirect draw with a zero count draws nothing"), so the record is a valid zero-size draw and is copied as it is. An indexed
//! record whose `indexCount` is 0 has no index to read, so its `firstIndex` is not checked against the bound index buffer (the kernel's `some` factor).
//!
//! Needs a device: `cargo test ... the_args_job_passes_a_record_of_zero -- --ignored`. No new rule; test code only.

use super::issue::arena::{DeviceRuns, Written};
use super::issue::barrier::VkRecorder;
use super::issue::seam::Recorder;
use super::resolve::{ArgsJob, Job, Resolver, Stamp};
use crate::gpu::vk::ctx;
use ash::vk;
use rdna::kernels as k;

#[test]
#[ignore]
fn the_args_job_passes_a_record_of_zero_count_or_zero_instances_unchanged_and_names_nothing() {
    let _device = crate::mem::test_state::DEVICE.lock();
    let _one_stream = super::bindless::one_stream();
    crate::gpu::vk::init().unwrap();
    let written = std::sync::Arc::new(Written::default());
    let mut rec = VkRecorder::new(vec![], written).unwrap();
    let c = ctx();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::INDIRECT_BUFFER;
    let mem = |bytes: u64| {
        let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
        unsafe { std::ptr::write_bytes(p, 0xEE, bytes as usize) };
        (b, p.cast::<u32>(), c.buffer_address(b))
    };
    let (_sb, sp, sa) = mem(4096);
    let (db, dp, _da) = mem(4096);
    let put = |p: *mut u32, at: usize, w: &[u32]| unsafe { w.iter().enumerate().for_each(|(i, v)| p.add(at + i).write(*v)) };
    // Indexed records of 20 bytes (indexCount, instanceCount, firstIndex, vertexOffset, firstInstance), 64 index elements bound: a count of 0 at a
    // first index inside the buffer, a count of 0 at a first index past it, 6 indices with 0 instances, and all zero.
    let indexed: [[u32; 5]; 4] = [[0, 1, 5, 0, 0], [0, 1, 100, 0, 0], [6, 0, 2, 0, 0], [0, 0, 0, 0, 0]];
    for (i, r) in indexed.iter().enumerate() {
        put(sp, 5 * i, r);
    }
    // Non-indexed records of 16 bytes (vertexCount, instanceCount, firstVertex, firstInstance) from dword 32: a count of 0, 0 instances, all zero.
    let plain: [[u32; 4]; 3] = [[0, 1, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0]];
    for (i, r) in plain.iter().enumerate() {
        put(sp, 32 + 4 * i, r);
    }
    // The control: an indexed record past the buffer with a count and an instance is still refused (the kernel did run and does refuse).
    put(sp, 64, &[10, 1, 100, 0, 0]);
    let base = ArgsJob { src: sa, guest: 0xA000, form: k::ARGS_FORM_INDEXED, count: 4, flags: k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE, src_stride: 20, dst_stride: 20, index_elems: 64, count_src: 0, count_dst: 0, tail_dst: 0, empty_last: 0, limits: [65535; 3], local: [1; 3] };
    let jobs = vec![
        Job::args(base.clone(), (db, 0)),
        Job::args(ArgsJob { src: sa + 128, guest: 0xB000, form: k::ARGS_FORM_DRAW, count: 3, src_stride: 16, dst_stride: 16, index_elems: 0, ..base.clone() }, (db, 128)),
        Job::args(ArgsJob { src: sa + 256, guest: 0xC000, count: 1, ..base.clone() }, (db, 256)),
    ];
    let table = DeviceRuns { version: 1, runs: std::sync::Arc::new(Vec::new()) };
    drop(super::bindless::table().unwrap());
    let cb = rec.cmd();
    let mut resolver = Resolver::new();
    assert!(resolver.record(cb, &jobs, Stamp::default(), 9, 0, rec.ring().address(), &table, false).unwrap());
    rec.submit_wait().unwrap();
    let d: Vec<u32> = (0..80).map(|i| unsafe { dp.add(i).read() }).collect();
    for (i, r) in indexed.iter().enumerate() {
        assert_eq!(&d[5 * i..5 * i + 5], r, "indexed record {i} passes unchanged");
    }
    for (i, r) in plain.iter().enumerate() {
        assert_eq!(&d[32 + 4 * i..32 + 4 * i + 4], r, "plain record {i} passes unchanged");
    }
    // The control: instanceCount zeroed, the rest kept.
    assert_eq!(&d[64..69], &[10, 0, 100, 0, 0]);
    // Only the control names a failure.
    let holes: Vec<(u64, String)> = rec.ring().holes_after_fence().iter().map(|h| (h.addr, h.name.clone())).collect();
    assert_eq!(holes, [(0xC000, "indirect_args_past_index_buffer".to_string())]);
}
