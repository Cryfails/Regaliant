//! The args job's index forms and record forms on a real device, under the Khronos validation layer (`covvgt3a`). Until now the index kernel was only
//! checked against its CPU twin (`rdna::kernels::index_form_output`); this runs the kernel itself: the parallel rewrite at 8, 16 and 32 bits (the compare,
//! the rebase of a 32-bit custom compare, a split into jobs), the walking forms (a line loop closed per segment and a rectangle list), the generated line
//! loop, the vertex offset added to the record forms, and the closing lines of an indirect line loop (`ARGS_CLOSE_LOOP`). Each output is compared word for
//! word with the CPU twin (`index_form_output_rebased`, `index_walk_cpu`) or with the record the form is defined to make. It also binds ranges of the args ring
//! (and one of the oversize buffers a long rewrite gets) as index buffers, which the validation layer refuses unless the buffer was made with the index
//! usage.
//!
//! Needs a device and the layer: `DS_VK_VALIDATION=1 VK_ADD_LAYER_PATH=<layer dir> cargo test ... index_form_device -- --ignored --test-threads=1`. The test
//! refuses to run without `DS_VK_VALIDATION` (it would prove nothing about the layer). No new rule; test code only.

use super::issue::arena::{DeviceRuns, Written};
use super::issue::barrier::VkRecorder;
use super::issue::seam::Recorder;
use super::resolve::{ArgsJob, Job, Resolver, Stamp};
use crate::gpu::vk::ctx;
use ash::vk;
use rdna::kernels as k;
use std::sync::atomic::Ordering;

/// The dword of a host buffer.
fn rd(p: *mut u32, at: usize, n: usize) -> Vec<u32> {
    (0..n).map(|i| unsafe { p.add(at + i).read() }).collect()
}

fn wr(p: *mut u32, at: usize, w: &[u32]) {
    for (i, v) in w.iter().enumerate() {
        unsafe { p.add(at + i).write(*v) };
    }
}

fn base(src: u64, form: u32, count: u32, flags: u32, src_stride: u32, dst_stride: u32) -> ArgsJob {
    ArgsJob { src, guest: 0xA000, form, count, flags, src_stride, dst_stride, index_elems: 0, count_src: 0, count_dst: 0, tail_dst: 0, empty_last: 0, limits: [0; 3], local: [1; 3] }
}

#[test]
#[ignore]
fn index_form_device_runs_every_index_and_record_form_under_the_validation_layer() {
    let _device = crate::mem::test_state::DEVICE.lock();
    assert!(std::env::var("DS_VK_VALIDATION").is_ok(), "run with DS_VK_VALIDATION=1 (and VK_ADD_LAYER_PATH): without the layer the test proves nothing");
    let _one_stream = super::bindless::one_stream();
    crate::gpu::vk::init().unwrap();
    assert!(crate::gpu::vk::VALIDATION_ON.load(Ordering::Relaxed), "the validation layer was not found (VK_ADD_LAYER_PATH)");
    let errors_before = crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed);
    let written = std::sync::Arc::new(Written::default());
    let mut rec = VkRecorder::new(vec![], written).unwrap();
    let c = ctx();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::INDIRECT_BUFFER;
    let mem = |bytes: u64| {
        let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
        unsafe { std::ptr::write_bytes(p, 0xEE, bytes as usize) };
        (b, p.cast::<u32>(), c.buffer_address(b))
    };
    // 64 KiB of sources and 64 KiB of outputs; every case has its own 4 KiB slice (1024 dwords) of each.
    let (_sb, sp, sa) = mem(1 << 16);
    let (db, dp, da) = mem(1 << 16);
    let slice = |n: usize| n * 1024;
    let mut jobs: Vec<Job> = Vec::new();
    // The cases, each: where its output is and what it must be.
    let mut want: Vec<(usize, Vec<u32>, &'static str)> = Vec::new();

    // 0: 8-bit parallel rewrite, restart on, compare 0x12: only the element equal to it becomes 0xFFFFFFFF; 0xFF (all ones of the width) is a vertex.
    let e8: Vec<u8> = vec![1, 0x12, 0xFF, 7, 0x12, 0, 0xFE, 0x80, 0x12, 3, 4, 5, 6];
    unsafe { std::ptr::copy_nonoverlapping(e8.as_ptr(), sp.cast::<u8>().add(slice(0) * 4), e8.len()) };
    let mut j = base(sa + 4 * slice(0) as u64, k::ARGS_FORM_INDEX, e8.len() as u32, k::ARGS_INDEX_RESTART, 1, 4);
    j.limits = [0x12, e8.len() as u32, 0];
    jobs.push(Job::args(j, (db, 4 * slice(0) as u64)));
    want.push((slice(0), e8.iter().map(|&e| if e == 0x12 { u32::MAX } else { u32::from(e) }).collect(), "8-bit compare"));

    // 1: 16-bit rewrite with the first element appended (a line loop without a restart), in two jobs (the second starts at the 6th output).
    let e16: Vec<u16> = vec![0x1234, 9, 0xFFFF, 0x1234, 77, 5, 6, 7, 8, 9];
    unsafe { std::ptr::copy_nonoverlapping(e16.as_ptr(), sp.cast::<u16>().add(slice(1) * 2), e16.len()) };
    let n = e16.len() as u32;
    for (first, cnt) in [(0u32, 6u32), (6, n + 1 - 6)] {
        let mut j = base(sa + 4 * slice(1) as u64 + 2 * u64::from(first), k::ARGS_FORM_INDEX, cnt, k::ARGS_INDEX_APPEND_FIRST, 2, 4);
        j.limits = [0, n, first];
        jobs.push(Job::args(j, (db, 4 * slice(1) as u64 + 4 * u64::from(first))));
    }
    let mut w1: Vec<u32> = e16.iter().map(|&e| u32::from(e)).collect();
    w1.push(0x1234);
    want.push((slice(1), w1, "16-bit append first in two jobs"));

    // 2: 32-bit custom compare C with the rebase C + 1: every element but C is element - (C + 1), C is the restart, 0xFFFFFFFF stays a vertex.
    let c32 = 0xFFFF_FFFEu32;
    let e32: Vec<u32> = vec![0, 1, c32, u32::MAX, 0x8000_0000, c32.wrapping_sub(1), c32, 5];
    wr(sp, slice(2), &e32);
    let mut j = base(sa + 4 * slice(2) as u64, k::ARGS_FORM_INDEX, e32.len() as u32, k::ARGS_INDEX_RESTART, 4, 4);
    j.index_elems = c32.wrapping_add(1);
    j.limits = [c32, e32.len() as u32, 0];
    jobs.push(Job::args(j, (db, 4 * slice(2) as u64)));
    want.push((slice(2), e32.iter().map(|&e| k::index_form_output_rebased(e, 0, 4, true, c32, None, c32.wrapping_add(1))).collect(), "32-bit rebase"));

    // 3: the walking line loop over 16-bit elements with the compare 0xFFFF: segments closed on their own first element, restarts kept, padding.
    let r = 0xFFFFu16;
    let w16: Vec<u16> = vec![5, 6, 7, r, 8, r, 9, 10, r, r, 1, 2, 3, 4];
    unsafe { std::ptr::copy_nonoverlapping(w16.as_ptr(), sp.cast::<u16>().add(slice(3) * 2), w16.len()) };
    let slots = w16.len() + w16.len() / 2;
    let mut j = base(sa + 4 * slice(3) as u64, k::ARGS_FORM_INDEX, slots as u32, k::ARGS_INDEX_RESTART | k::ARGS_INDEX_WALK_LOOP, 2, 4);
    j.limits = [u32::from(r), w16.len() as u32, 0];
    jobs.push(Job::args(j, (db, 4 * slice(3) as u64)));
    let el: Vec<u32> = w16.iter().map(|&e| u32::from(e)).collect();
    want.push((slice(3), k::index_walk_cpu(&el, u32::from(r), 0, slots, true), "walking line loop"));

    // 4: the walking rectangle list over 32-bit elements with a rebased custom compare: complete groups only, zero groups as padding.
    let rc = 0x77u32;
    let rect: Vec<u32> = vec![1, 2, 3, 4, rc, 5, 6, 7, 8, 9, rc, 10, 11, 12, 13, 14, 15, u32::MAX];
    wr(sp, slice(4), &rect);
    let slots = rect.len() / 3 * 3;
    let mut j = base(sa + 4 * slice(4) as u64, k::ARGS_FORM_INDEX, slots as u32, k::ARGS_INDEX_RESTART | k::ARGS_INDEX_WALK_RECT, 4, 4);
    j.index_elems = rc + 1;
    j.limits = [rc, rect.len() as u32, 0];
    jobs.push(Job::args(j, (db, 4 * slice(4) as u64)));
    want.push((slice(4), k::index_walk_cpu(&rect, rc, rc + 1, slots, false), "walking rectangle list"));

    // 5: the generated line loop of 5 vertices: 0 1 2 3 4 0.
    let j = base(0, k::ARGS_FORM_INDEX, 6, k::ARGS_INDEX_GENERATE | k::ARGS_INDEX_APPEND_FIRST, 4, 4);
    let mut j = j;
    j.limits = [0, 5, 0];
    jobs.push(Job::args(j, (db, 4 * slice(5) as u64)));
    want.push((slice(5), vec![0, 1, 2, 3, 4, 0], "generated line loop"));

    // 6: the vertex offset added to the record forms (ARGS_ADD_VERTEX, the value in limit y, 32-bit wrapping): an indexed record's vertex offset and a
    // draw's first vertex; every other word as it was.
    let add = 0xFFFF_FFF0u32;
    wr(sp, slice(6), &[6, 2, 4, 0, 0, 3, 1, 8, 0, 0]);
    let mut j = base(sa + 4 * slice(6) as u64, k::ARGS_FORM_INDEXED, 2, k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE | k::ARGS_ADD_VERTEX, 20, 20);
    j.index_elems = 64;
    j.limits = [0, add, 0];
    jobs.push(Job::args(j, (db, 4 * slice(6) as u64)));
    want.push((slice(6), vec![6, 2, 4, add, 0, 3, 1, 8, add, 0], "indexed records plus the vertex offset"));
    wr(sp, slice(7), &[9, 1, 0, 0, 4, 3, 0, 0]);
    let mut j = base(sa + 4 * slice(7) as u64, k::ARGS_FORM_DRAW, 2, k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE | k::ARGS_ADD_VERTEX, 16, 16);
    j.limits = [0, 5, 0];
    jobs.push(Job::args(j, (db, 4 * slice(7) as u64)));
    want.push((slice(7), vec![9, 1, 5, 0, 4, 3, 5, 0], "draw records plus the first vertex"));
    // ... and with the flag clear the records are copied as before (must change nothing).
    wr(sp, slice(8), &[6, 2, 4, 0, 0]);
    let mut j = base(sa + 4 * slice(8) as u64, k::ARGS_FORM_INDEXED, 1, k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE, 20, 20);
    j.index_elems = 64;
    j.limits = [0, 99, 0];
    jobs.push(Job::args(j, (db, 4 * slice(8) as u64)));
    want.push((slice(8), vec![6, 2, 4, 0, 0], "no flag, no offset"));

    // 9: the closing lines of an indirect indexed line loop over 16-bit indices 100, 101, ..: records (5 indices from 3, 2 instances), (1 index), (0 indices),
    // (4 indices from 60, an instance word of 1); the pair of a record is its last and its first index; a record of fewer than two draws no instance.
    let idx: Vec<u16> = (0..64u16).map(|i| 100 + i).collect();
    unsafe { std::ptr::copy_nonoverlapping(idx.as_ptr(), sp.cast::<u16>().add(slice(10) * 2), idx.len()) };
    let recs: [[u32; 5]; 4] = [[5, 2, 3, 0, 0], [1, 1, 0, 0, 0], [0, 1, 4, 0, 0], [4, 1, 60, 0, 0]];
    for (i, r) in recs.iter().enumerate() {
        wr(sp, slice(9) + 5 * i, r);
    }
    let ib = sa + 4 * slice(10) as u64;
    let mut j = base(sa + 4 * slice(9) as u64, k::ARGS_FORM_INDEXED, 4, k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE | k::ARGS_CLOSE_LOOP | k::ARGS_ADD_VERTEX, 20, 20);
    j.index_elems = 64;
    j.limits = [0, 7, 0];
    j.local = [ib as u32, (ib >> 32) as u32, 2];
    jobs.push(Job::args(j, (db, 4 * slice(9) as u64)));
    let mut w9 = vec![
        2, 2, 0, 7, 0, // record 0
        2, 0, 2, 7, 0, // record 1: one index, no line
        2, 0, 4, 7, 0, // record 2: none
        2, 1, 6, 7, 0, // record 3
    ];
    // The pairs follow the records (4 * 20 bytes): (last, first) of each live record, zeros for the others.
    w9.extend([idx[7], idx[3], 0, 0, 0, 0, idx[63], idx[60]].map(u32::from));
    want.push((slice(9), w9, "closing lines of an indexed line loop"));

    // 11: the same for a draw that is not indexed: the vertex numbers themselves (the record's first vertex is 0).
    wr(sp, slice(11), &[4, 1, 0, 0, 3, 2, 0, 0]);
    let mut j = base(sa + 4 * slice(11) as u64, k::ARGS_FORM_DRAW, 2, k::ARGS_ZERO_VERTEX | k::ARGS_ZERO_INSTANCE | k::ARGS_CLOSE_LOOP, 16, 20);
    j.local = [0, 0, 0];
    jobs.push(Job::args(j, (db, 4 * slice(11) as u64)));
    want.push((slice(11), vec![2, 1, 0, 0, 0, 2, 2, 2, 0, 0, 3, 0, 2, 0], "closing lines of a draw that is not indexed"));

    // 12: a long job: 3000 outputs of one parallel job (the per-job count a long rewrite grows to) are exact.
    let long: Vec<u32> = (0..3000u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    // (A 3000 element source does not fit a slice: it has the tail of the buffers, past slice 11.)
    let long_at = 12 * 1024usize;
    wr(sp, long_at, &long);
    let mut j = base(sa + 4 * long_at as u64, k::ARGS_FORM_INDEX, 3001, k::ARGS_INDEX_APPEND_FIRST, 4, 4);
    j.limits = [0, 3000, 0];
    jobs.push(Job::args(j, (db, 4 * long_at as u64)));
    let mut w12 = long.clone();
    w12.push(long[0]);
    want.push((long_at, w12, "one job of 3001 outputs"));

    let table = DeviceRuns { version: 1, runs: std::sync::Arc::new(Vec::new()) };
    drop(super::bindless::table().unwrap());
    let cb = rec.cmd();
    let mut resolver = Resolver::new();
    assert!(resolver.record(cb, &jobs, Stamp::default(), 9, 0, rec.ring().address(), &table, false).unwrap());
    // The args ring's ranges are index buffers (a rewrite binds them), and so is the dedicated buffer of a range too long for the ring.
    let (ring_buf, ring_at, _) = resolver.args_alloc(256).unwrap();
    let (long_buf, long_off, _) = resolver.args_alloc(5 << 20).unwrap();
    unsafe {
        c.device.cmd_bind_index_buffer(cb, ring_buf, ring_at, vk::IndexType::UINT32);
        c.device.cmd_bind_index_buffer(cb, long_buf, long_off, vk::IndexType::UINT32);
    }
    rec.submit_wait().unwrap();
    for (at, expected, name) in &want {
        assert_eq!(&rd(dp, *at, expected.len()), expected, "{name}");
    }
    // A job writes only its own slots: the word after the walking line loop's last slot is untouched.
    assert_eq!(rd(dp, slice(3) + (14 + 7), 1), [0xEEEE_EEEE]);
    let holes: Vec<(u64, String)> = rec.ring().holes_after_fence().iter().map(|h| (h.addr, h.name.clone())).collect();
    assert!(holes.is_empty(), "no record is refused: {holes:?}");
    let _ = da;
    assert_eq!(crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed), errors_before, "the validation layer reported an error");
}

/// One phase of the scanning form (`rdna::kernels::ARGS_FORM_SCAN`) as the planner builds it: `jobs` jobs that take the cells `job, job + jobs, ..`.
#[allow(clippy::too_many_arguments)]
fn scan_phase(
    second: bool, jobs: u32, records: u32, blocks: u32, lines: bool, src: u64, width: u32, reset: u32, delta: u32, elems: u32, summary: u64, out: u64, cap: u32,
    record: Option<(u64, u32, u64, u32, u64, u32, u32)>, dst: (vk::Buffer, u64),
) -> Vec<Job> {
    (0..jobs)
        .map(|job| {
            let (rsrc, rstride, rdst, rdstride, count_word, bound, rflags) = record.unwrap_or((0, 0, 0, 0, 0, 0, 0));
            let flags = if lines { k::ARGS_INDEX_WALK_LOOP } else { k::ARGS_INDEX_WALK_RECT }
                | k::ARGS_INDEX_RESTART
                | if second { k::ARGS_SCAN_WRITE } else { k::ARGS_SCAN_COUNT }
                | if record.is_some() { k::ARGS_SCAN_RECORDS | rflags } else { 0 };
            let mut a = base(src, k::ARGS_FORM_SCAN, records, flags, width, rdstride);
            a.index_elems = delta;
            a.count_src = count_word;
            a.limits = [reset, elems, 0];
            let words = [
                job, jobs, records * blocks, blocks, summary as u32, (summary >> 32) as u32, out as u32, (out >> 32) as u32, cap, rsrc as u32, (rsrc >> 32) as u32, rstride,
                rdst as u32, (rdst >> 32) as u32, bound,
            ];
            Job::args_scan(a, &words, dst)
        })
        .collect()
}

/// The scanning form on a device (`covvgt4a`): phase A and phase B, the second a batch of its own (`Resolver::close_batch`) after the first's barrier,
/// run by the real kernel under the validation layer, with fewer jobs than cells (a job takes cells in turn). Direct ranges of a line loop and a
/// rectangle list (one rebased by a custom 32-bit compare) are compared slot for slot, padding included, with the serial walk (`index_walk_cpu`); the
/// records of an indirect draw (a range past the bound buffer, a nonzero vertex word, a count word that cuts the records, an empty record) are compared
/// with the prefix the record's own count names, and the record's index count and first index are the ones the form writes (the other words are
/// untouched).
#[test]
#[ignore]
fn index_scan_device_runs_both_phases_under_the_validation_layer() {
    let _device = crate::mem::test_state::DEVICE.lock();
    assert!(std::env::var("DS_VK_VALIDATION").is_ok(), "run with DS_VK_VALIDATION=1 (and VK_ADD_LAYER_PATH): without the layer the test proves nothing");
    let _one_stream = super::bindless::one_stream();
    crate::gpu::vk::init().unwrap();
    assert!(crate::gpu::vk::VALIDATION_ON.load(Ordering::Relaxed), "the validation layer was not found (VK_ADD_LAYER_PATH)");
    let errors_before = crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed);
    let written = std::sync::Arc::new(Written::default());
    let mut rec = VkRecorder::new(vec![], written).unwrap();
    let c = ctx();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::INDIRECT_BUFFER;
    let mem = |bytes: u64| {
        let (b, _, p) = c.host_buffer(bytes, usage).unwrap();
        unsafe { std::ptr::write_bytes(p, 0xEE, bytes as usize) };
        (b, p.cast::<u32>(), c.buffer_address(b))
    };
    let (_sb, sp, sa) = mem(1 << 18);
    let (db, dp, da) = mem(1 << 20);
    let (_mb, _mp, ma) = mem(1 << 16);
    let mut lcg = 0x1234_5678u32;
    let mut next = move |m: u32| {
        lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (lcg >> 8) % m
    };
    let mut phase_a: Vec<Job> = Vec::new();
    let mut phase_b: Vec<Job> = Vec::new();
    // (output dword, expected words, name) for the direct cases.
    let mut want: Vec<(usize, Vec<u32>, &'static str)> = Vec::new();

    // Direct draws: a line loop of 1000 and a rectangle list of 777 32-bit elements (restart value 7 among 50), 4 and 5 blocks over 3 and 2 jobs.
    let direct: [(bool, usize, u32, u32, u32, u32, u32, &'static str); 3] = [
        (true, 1000, 4, 3, 7, 0, 50, "direct line loop"),
        (false, 777, 5, 2, 7, 0, 50, "direct rectangle list"),
        (true, 300, 3, 2, 0xFFFF_FFF0, 0xFFFF_FFF1, 20, "direct line loop with a rebased custom compare"),
    ];
    let mut s_at = 0usize;
    let mut d_at = 0usize;
    let mut m_at = 0u64;
    for (lines, n, blocks, jobs, reset, delta, spread, name) in direct {
        let el: Vec<u32> = (0..n as u32)
            .map(|i| if delta != 0 { if i % 17 == 5 { reset } else { delta.wrapping_add(next(spread)) } } else { next(spread) })
            .collect();
        wr(sp, s_at, &el);
        let cap = if lines { n + n / 2 } else { n / 3 * 3 };
        let (src, out) = (sa + 4 * s_at as u64, da + 4 * d_at as u64);
        phase_a.extend(scan_phase(false, jobs, 1, blocks, lines, src, 4, reset, delta, n as u32, ma + m_at, out, cap as u32, None, (db, 0)));
        phase_b.extend(scan_phase(true, jobs, 1, blocks, lines, src, 4, reset, delta, n as u32, ma + m_at, out, cap as u32, None, (db, 0)));
        want.push((d_at, k::index_walk_cpu(&el, reset, delta, cap, lines), name));
        s_at += n.next_multiple_of(64);
        d_at += cap.next_multiple_of(64);
        m_at += 16 * u64::from(blocks);
    }

    // The records of an indirect draw over a bound range of 64 16-bit elements (values 100..110, the restart 0xFFFF about every 7th), indexed records of five
    // words, six of them with the count word 5: R0 live, R1 empty, R2 live, R3 past the range, R4 a nonzero vertex word (ARGS_ZERO_VERTEX), R5 cut by the count.
    let bound: Vec<u16> = (0..64u32).map(|i| if next(7) == 0 || i == 40 { 0xFFFF } else { 100 + next(10) as u16 }).collect();
    unsafe { std::ptr::copy_nonoverlapping(bound.as_ptr(), sp.cast::<u16>().add(s_at * 2), bound.len()) };
    let bound_addr = sa + 4 * s_at as u64;
    let el16: Vec<u32> = bound.iter().map(|&e| u32::from(e)).collect();
    s_at += 64;
    let recs: [[u32; 5]; 6] = [[20, 1, 3, 0, 0], [0, 1, 0, 0, 0], [30, 1, 34, 0, 0], [10, 1, 60, 0, 0], [9, 1, 0, 5, 0], [9, 1, 0, 0, 0]];
    let rec_at = s_at;
    for (i, r) in recs.iter().enumerate() {
        wr(sp, rec_at + 5 * i, r);
    }
    s_at += 64;
    let count_at = s_at;
    wr(sp, count_at, &[5]);
    s_at += 64;
    let mut record_sets = Vec::new();
    for lines in [true, false] {
        let cap = if lines { 64 + 32 } else { 63 };
        let dst_at = d_at;
        for i in 0..6 {
            wr(dp, dst_at + 5 * i, &[0xEEEE_EEEE, 1, 0xEEEE_EEEE, 0, 0]);
        }
        d_at += 64;
        let out_at = d_at;
        d_at += (6 * cap as usize).next_multiple_of(64);
        let (blocks, jobs) = (3u32, 4u32);
        let rflags = k::ARGS_ZERO_VERTEX | k::ARGS_COUNT_WORD;
        let record = Some((sa + 4 * rec_at as u64, 20u32, da + 4 * dst_at as u64, 20u32, sa + 4 * count_at as u64, 64u32, rflags));
        phase_a.extend(scan_phase(false, jobs, 6, blocks, lines, bound_addr, 2, 0xFFFF, 0, 64, ma + m_at, da + 4 * out_at as u64, cap, record, (db, 0)));
        phase_b.extend(scan_phase(true, jobs, 6, blocks, lines, bound_addr, 2, 0xFFFF, 0, 64, ma + m_at, da + 4 * out_at as u64, cap, record, (db, 0)));
        m_at += 16 * u64::from(6 * blocks);
        record_sets.push((lines, cap as usize, dst_at, out_at));
    }

    let table = DeviceRuns { version: 1, runs: std::sync::Arc::new(Vec::new()) };
    drop(super::bindless::table().unwrap());
    let cb = rec.cmd();
    let mut resolver = Resolver::new();
    assert!(resolver.record(cb, &phase_a, Stamp::default(), 9, 0, rec.ring().address(), &table, false).unwrap());
    // The second phase reads what the first wrote: a batch of its own, after the first's barrier.
    resolver.close_batch();
    assert!(resolver.record(cb, &phase_b, Stamp::default(), 9, 0, rec.ring().address(), &table, false).unwrap());
    rec.submit_wait().unwrap();
    for (at, expected, name) in &want {
        assert_eq!(&rd(dp, *at, expected.len()), expected, "{name}");
    }
    for (lines, cap, dst_at, out_at) in record_sets {
        let kind = if lines { "line loop" } else { "rectangle list" };
        // (first, count) of the records the draw uses after the packet's checks and the count word.
        let live: [Option<(usize, usize)>; 6] = [Some((3, 20)), Some((0, 0)), Some((34, 30)), None, None, None];
        for (r, l) in live.iter().enumerate() {
            let words = rd(dp, dst_at + 5 * r, 5);
            let (first, count) = l.unwrap_or((0, 0));
            let (want_out, total) = if l.is_some() { k::index_scan_cpu(&el16[first..first + count], 0xFFFF, 0, 1, cap, lines, false, 0xEEEE_EEEE) } else { (Vec::new(), 0) };
            assert_eq!(words[0], total, "{kind}: record {r} index count");
            assert_eq!(words[2], (r * cap) as u32, "{kind}: record {r} first index");
            assert_eq!((words[1], words[3], words[4]), (1, 0, 0), "{kind}: record {r}'s other words are untouched");
            if l.is_some() {
                assert_eq!(rd(dp, out_at + r * cap, total as usize), want_out[..total as usize].to_vec(), "{kind}: record {r}");
            }
        }
    }
    let holes: Vec<(u64, String)> = rec.ring().holes_after_fence().iter().map(|h| (h.addr, h.name.clone())).collect();
    assert!(holes.is_empty(), "no record is refused: {holes:?}");
    assert_eq!(crate::gpu::vk::VALIDATION_ERRORS.load(Ordering::Relaxed), errors_before, "the validation layer reported an error");
}
