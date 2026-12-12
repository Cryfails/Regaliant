use super::*;
use crate::gpu::native_frame::{
    images::{ImageDiagnosticsOn, NativeImages, WithImageWhatIf, WithPictures},
    issue::{arena::{DeviceRuns, Written}, barrier::VkRecorder, seam::{ImageStore, Recorder}, allwhy::what_if::On},
    prtpics::policy::Record,
};
use rdna::seal::WitnessBatch;
use std::sync::Arc;

pub(crate) fn picture_batches() -> Vec<WitnessBatch> {
    let _device = crate::mem::test_state::DEVICE.lock();
    let _stream = super::super::bindless::one_stream();
    crate::gpu::vk::init().expect("Vulkan for the native picture batch");
    let mut rec = VkRecorder::<Record>::with_pictures(Vec::new(), Arc::new(Written::default())).unwrap();
    rec.reset_picture_descriptors();
    rec.submit_wait().unwrap();
    let offered = rec.picture_resolve_jobs().expect("picture output job limit");
    assert!(offered >= 1);
    // A two-job recording with one-job chunks reaches the intermediate wait.
    let limit = 1;
    let mut images = NativeImages::<WithPictures<WithImageWhatIf<ImageDiagnosticsOn>, Record>>::with_diagnostics();
    images.picture_what_if_visits().unwrap().staging_fixture();

    // The empty command reaches the scheduler with no first chunk. No record or fence may run.
    let start = rec.recording();
    record_picture_batches::<On>(&mut rec, limit, &[], 0, &mut images, |_, _, _, _, _| panic!("empty picture command recorded jobs")).unwrap();
    assert_eq!(rec.recording(), start);

    let device = ctx();
    let (buffer, memory, _) = device.host_buffer(32, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
    let mut job = Job::image([0; 8].into_iter().map(Src::Known).collect(), 0, 1);
    job.block = (buffer, 0);
    let mut next = job.clone();
    next.block = (buffer, 16);
    let jobs = [job, next];
    let canonical = rec.ring().address();
    let runs = DeviceRuns { version: 1, runs: Arc::new(Vec::new()) };
    let mut resolver = Resolver::new();
    for fail_wait in [false, true] {
        if fail_wait {
            rec.fail_next_picture_wait();
        }
        let mut calls = 0;
        let result = record_picture_batches::<On>(&mut rec, limit, &jobs, 0, &mut images, |cb, chunk, stamp, ring, evidence| {
            calls += 1;
            resolver.record_pictures_with(cb, chunk, stamp, 9, 2, canonical, &runs, ring, evidence)
        });
        if fail_wait {
            assert_eq!(result, Err("vk_wait_failed"));
            assert_eq!(calls, 1);
        } else {
            result.unwrap();
            assert_eq!(calls, 2);
        }
        // The injected wait failure completes the Vulkan fence and skips the
        // drain. The fixture recorder then recovers the fenced picture ring.
        rec.submit_wait().unwrap();
    }
    rec.begin_picture_resolve().unwrap();
    assert_eq!(
        record_picture_batches::<On>(&mut rec, limit, &jobs, 0, &mut images, |_, _, _, _, _| panic!("pending ring allowed job encoding")),
        Err("prt_picture_descriptor_ring_fence_pending"),
    );
    rec.submit_wait().unwrap();

    // The same native encoder can refuse the word count, the chain length or
    // the 30-bit operand. Each must fail both on the first chunk and after a
    // completed intermediate wait, before any later chunk can be encoded.
    let good = jobs[0].clone();
    let mut words = good.clone();
    words.words.push(Src::Known(0));
    let mut chain = good.clone();
    chain.words[0] = Src::Chain(Chain { base: 0x10_0000, ops: vec![Op::Deref64(0); rdna::kernels::RESOLVE_MAX_OPS + 1] });
    for op in [Op::Deref64 as fn(u32) -> Op, Op::Deref32, Op::AlignedDeref32, Op::Lo, Op::Hi] {
        let mut width = good.clone();
        width.words[0] = Src::Chain(Chain { base: 0x10_0000, ops: vec![op(1 << 30)] });
        for invalid in [&words, &chain, &width] {
            for after_fence in [false, true] {
                let sequence = if after_fence { vec![good.clone(), invalid.clone()] } else { vec![invalid.clone()] };
                let returned = record_picture_batches::<On>(&mut rec, limit, &sequence, 0, &mut images,
                    |cb, chunk, stamp, ring, evidence| resolver.record_pictures_with(cb, chunk, stamp, 9, 2,
                        canonical, &runs, ring, evidence));
                assert_eq!(returned, Err(refusal::REFUSED));
                rec.submit_wait().unwrap();
            }
        }
    }
    // Use a valid zero-record indirect job. It records a real dispatch with
    // an empty argument copy and cannot dereference the unused source.
    let args = Job::args(ArgsJob {
        src: device.buffer_address(buffer), guest: 0x10_0000, form: rdna::kernels::ARGS_FORM_DISPATCH,
        count: 0, flags: 0, src_stride: 12, dst_stride: 12, index_elems: 0, count_src: 0, count_dst: 0, tail_dst: 0, empty_last: 0,
        limits: [1; 3], local: [1; 3],
    }, (buffer, 16));
    for sequence in [vec![args.clone()], vec![good, args]] {
        record_picture_batches::<On>(&mut rec, limit, &sequence, 0, &mut images,
            |cb, chunk, stamp, ring, evidence| resolver.record_pictures_with(cb, chunk, stamp, 9, 2,
                canonical, &runs, ring, evidence)).unwrap();
        rec.submit_wait().unwrap();
    }
    unsafe {
        device.device.unmap_memory(memory);
        device.device.destroy_buffer(buffer, None);
        device.device.free_memory(memory, None);
    }
    let visits = images.picture_what_if_visits().unwrap();
    let mut batches = visits.take_image_batches();
    batches.push(visits.take_sealed());
    batches
}

pub(crate) fn resolver_batches() -> (Vec<WitnessBatch>, Vec<rdna::seal::Input>) {
    use crate::gpu::native_frame::{
        bindless::{self, Key, Purpose, Value},
        compute::GuestRange,
        issue::allwhy::{Collect, ReplayDiagnostics, what_if::Scope},
    };
    use rdna::seal::Run;

    let _device = crate::mem::test_state::DEVICE.lock();
    let _stream = bindless::one_stream();
    crate::gpu::vk::init().expect("Vulkan for the resolver writer");
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let c = ctx();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let (source, source_memory, source_ptr) = c.host_buffer(4096, usage).unwrap();
    let (output, output_memory, output_ptr) = c.host_buffer(4096, usage).unwrap();
    let base = 0x1_0000_0000u64;
    let data = base + 0x300;
    let descriptor = [0x7afe1, 0x25345, 0x31, 0x8f000004, 0x51, 0x67, 0x71, 0x89];
    {
        let mut table = bindless::table().unwrap();
        table.test_key(Key::tsharp(&descriptor, Purpose::SampledReadOnly), Value {
            index: 13, dim: 0, class: 0, binding: 1, layout_ok: 1,
        });
    }
    unsafe {
        std::ptr::write_bytes(source_ptr, 0, 4096);
        source_ptr.cast::<u64>().write(data);
        source_ptr.add(0x300).cast::<u32>().write(0x12345678);
        std::ptr::write_bytes(output_ptr, 0, 4096);
    }
    let runs = DeviceRuns { version: 1, runs: Arc::new(vec![DevRun {
        start: base, end: base + 4096, dev: c.buffer_address(source),
    }]) };
    let ptr = Src::Chain(Chain { base, ops: vec![Op::Deref64(0)] });
    let buffer_words = [0x300, 1 | 16 << 16, 4, 0x3FAC]; // a bound format: FORMAT 0 is an unbound V# with no records (covdesc R1)
    let mut resolver = Resolver::new();
    let mut unrun = Unrun::default();
    unrun.cmd = At { queue: 2, seq: 8, submit: 0, packet: 0 }.cmd();
    unrun.note(GuestRange { base: data, len: 16 });

    let mut marks = HashMap::new();
    let queue = 2;
    for seq in 9..=16 {
        let mut job = match seq {
            9..=11 => Job::load(ptr.clone(), 0, 0, 1),
            12..=14 => Job::buffer(buffer_words.into_iter().map(Src::Known).collect(), 0, 8, (0, 0), false),
            _ => Job::image(descriptor.into_iter().map(Src::Known).collect(), 0, 1),
        };
        job.block = (output, u64::from(seq - 9) * 128);
        let mut images = HashMap::new();
        if seq == 16 {
            images.insert((1, 13), ("fixture_unproved_view", 0x9000, 2));
        }
        let prefix_len = usize::from(matches!(seq, 10 | 13));
        let unknown = u64::from(matches!(seq, 11 | 14));
        marks.insert((queue, u64::from(seq)), Mark { log_len: prefix_len, unknown, images });
        let stamp = Stamp { recording: rec.recording(), start: 0, now: 0 };
        let rb = rec.ring().address();
        resolver.record(rec.cmd(), &[job], stamp, seq, queue, rb, &runs, true).unwrap();
    }
    rec.submit_wait().unwrap();
    assert_eq!(unsafe { output_ptr.cast::<u32>().read() }, 0x12345678);
    let mut scope = Scope::default();
    let (holes, uses, _) = rec.ring().after_fence_with_diagnostics::<On>(rec.recording(), || &mut scope);
    assert!(holes.is_empty(), "{holes:?}");
    let capture = scope.take_fenced_resolver_uses().unwrap();
    assert_eq!(capture.entries.len(), 8);
    assert_eq!(uses.len(), 8);
    assert!(uses.iter().all(|u| u.queue == queue));
    for (entry, span) in &capture.entries {
        assert_eq!(span.end - span.start, super::super::ring::ENTRY_BYTES as u64);
        if entry.seq < 15 {
            assert!(matches!(entry.code, rc::USE_LOAD | rc::USE_BUFFER));
            assert_eq!(entry.addr, data);
        } else {
            assert_eq!((entry.code, entry.addr, entry.extra), (rc::USE_IMAGE, 1, 13));
        }
    }

    let class = |row, use_: &UseEntry| match row {
        PREFIX_ROW => match use_.seq {
            9 | 12 => "clear_prefix",
            10 | 13 => "overlapping_prefix",
            11 | 14 => "unknown_prefix",
            _ => unreachable!(),
        },
        SELECTED_SLOT_ROW => if use_.seq == 15 { "proved_slot" } else { "unproved_slot" },
        USE_PROOF_ROW => if matches!(use_.seq, 9 | 12 | 15) { "proven_use" } else { "refused_use" },
        GLOBAL_TAINT_ROW => "rejected_stream",
        _ => unreachable!(),
    };
    let mut evidence = UseSeal { run: Run::Fixture, class, complete: true, ..UseSeal::replay(&capture) };
    let mut expected = Vec::new();
    for (index, entry) in uses.iter().enumerate() {
        let row = if entry.code == rc::USE_IMAGE { SELECTED_SLOT_ROW } else { PREFIX_ROW };
        expected.push(evidence.input(USE_PROOF_ROW, entry, index).unwrap());
        expected.push(evidence.input(row, entry, index).unwrap());
    }
    let first_failure = uses.iter().position(|u| u.seq == 10).unwrap();
    expected.push(evidence.input(GLOBAL_TAINT_ROW, &uses[first_failure], first_failure).unwrap());
    let mut frame = Collect::start(&Default::default(), 0);
    *MARKS.lock() = Some(marks);
    let checked = strict_check_into::<true, true>(
        &uses, &unrun, Some(Collect::collecting(&mut frame)), Some(&mut evidence),
    );
    assert_eq!(checked.iter().filter(|h| h.name == super::super::compute::refusal::UNRUN_WRITER_READ).count(), 4);
    assert_eq!(checked.iter().filter(|h| h.name == "fixture_unproved_view").count(), 1);
    assert_eq!(checked.last().unwrap().name, "ring_taints_after:10");

    let mut clean = UseSeal {
        run: Run::Fixture, complete: true, class: |row, _| match row {
            USE_PROOF_ROW => "proven_use", PREFIX_ROW => "clear_prefix", SELECTED_SLOT_ROW => "proved_slot",
            GLOBAL_TAINT_ROW => "cleared_stream", _ => unreachable!(),
        },
        ..UseSeal::replay(&capture)
    };
    // Reuse the same actual fenced writer input in a second read-only
    // fixture scope, with a different wholly admitted command-time book.
    let inputs: Vec<_> = uses.iter().enumerate().flat_map(|(index, u)| {
        let row = if u.code == rc::USE_IMAGE { SELECTED_SLOT_ROW } else { PREFIX_ROW };
        [clean.input(USE_PROOF_ROW, u, index).unwrap(), clean.input(row, u, index).unwrap()]
    }).collect();
    expected.extend(inputs);
    let last = uses.len() - 1;
    expected.push(clean.input(GLOBAL_TAINT_ROW, &uses[last], last).unwrap());
    *MARKS.lock() = Some(uses.iter().map(|u| ((u.queue, u64::from(u.seq)), Mark {
        log_len: 0, unknown: 0, images: HashMap::new(),
    })).collect());
    assert!(strict_check_into::<true, true>(
        &uses, &Unrun::default(), Some(Collect::collecting(&mut frame)), Some(&mut clean),
    ).is_empty());

    unsafe {
        c.device.unmap_memory(source_memory);
        c.device.destroy_buffer(source, None);
        c.device.free_memory(source_memory, None);
        c.device.unmap_memory(output_memory);
        c.device.destroy_buffer(output, None);
        c.device.free_memory(output_memory, None);
    }
    (vec![evidence.proof, evidence.prefix, evidence.slot, evidence.taint,
        clean.proof, clean.prefix, clean.slot, clean.taint], expected)
}
