use super::*;
use crate::gpu::native_frame::probe_seal::observed_probe_slot;
use rdna::seal::{Run, WitnessBatch};

pub(crate) fn private_dispatch_seal_fixtures() -> WitnessBatch {
    let _lock = crate::gpu::native_frame::bindless::one_stream();
    let mut batch = WitnessBatch::default();
    if device::init().is_err() {
        return batch;
    }
    let mut samplers = readback::SamplerCache::new(None);
    let mut jobs = Vec::new();
    // RDNA2 ISA SOP1 S_MOV_B32 (42), SOPP S_BRANCH, and S_ENDPGM.
    // Both programs contain the same observed instruction. The branch
    // skips it in the second program but still launches an invocation.
    for (trial, (words, groups)) in [
        (&[0xbe80_03aa, 0xbf81_0000u32][..], [1, 1, 1]),
        (&[0xbf82_0001, 0xbe80_03aa, 0xbf81_0000][..], [2, 1, 1]),
    ].into_iter().enumerate() {
        let code = rdna::decode_native_program(words).unwrap();
        let regs = ComputeRegs { rsrc1: 0, rsrc2: 2, num_thread: [1; 3] };
        let plan = analysis::analyze_native(&code, regs.user_sgprs() as u16, 0, &regs.seeds());
        let spec = native_spec(&regs, false, Vec::new());
        let probe = envelope(&code, &spec, &plan).unwrap();
        let job = Job {
            code, words: words.to_vec(), plan, spec, user: [0; 32], probe, groups,
            draw: Draw::SINGLE, missing_users: 0, graphics: None,
        };
        let at = At { queue: 0, submit: 1, seq: trial as u64, packet: 0 };
        jobs.push((prepare(job, &mut samplers).unwrap(), vec![at]));
    }
    let mut cost = Cost::default();
    Batch::create(device::ctx()).unwrap().run(&jobs, &mut cost).unwrap();
    assert_eq!(cost.submits, 1);
    for (trial, (job, waiters)) in jobs.iter().enumerate() {
        let Observations::Complete(rows) = job.witness().unwrap() else {
            panic!("the private dispatch exceeded its result buffer");
        };
        assert_eq!(rows.len(), job.groups[0] as usize);
        for row in rows {
            let observed = observed_probe_slot(&mut batch, Run::Fixture, waiters[0], row.hits, row.value);
            assert_eq!(observed, (trial == 0).then_some(42));
        }
    }
    batch
}

#[test]
fn captured_graphics_descriptors_keep_word_failures_and_native_forms() {
    use crate::gpu::native_frame::issue::seam::ImageUses;
    let image = [0x1000, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
    assert_eq!(validate_graphics_descriptor(ResKind::Image, ImageUses::default(), image.map(Ok)),
        Ok("tsharp_single_sample_fields"));
    for (kind, used) in [
        (ResKind::Image, 8), (ResKind::Buffer, 4), (ResKind::ImageTable, 4),
        (ResKind::Sampler, 4), (ResKind::Global, 2),
    ] {
        for i in 0..used {
            let mut row = [Ok(0); 8];
            row[i] = Err("descriptor_snapshot_chain_source_unproved");
            assert_eq!(validate_graphics_descriptor(kind, ImageUses::default(), row),
                Err("descriptor_snapshot_chain_source_unproved"));
        }
    }
    let mut buffer = [Err("unused"); 8];
    buffer[..4].copy_from_slice(&[Ok(0); 4]);
    assert_eq!(validate_graphics_descriptor(ResKind::Buffer, ImageUses::default(), buffer),
        Ok("vsharp_fields"));
    buffer[3] = Ok(3 << 30);
    assert_eq!(validate_graphics_descriptor(ResKind::Buffer, ImageUses::default(), buffer),
        Err(crate::gpu::desc::Vsharp::decode(&[0, 0, 0, 3 << 30]).unmapped_field().unwrap()));
}

#[test]
fn private_integer_storage_atomics_use_the_reported_stage_features() {
    use crate::gpu::offer::{Offer, Report};
    for vertex in [false, true] {
        for fragment in [false, true] {
            let mut report = Report::default();
            report.features.vertex_pipeline_stores_and_atomics = vertex;
            report.features.fragment_stores_and_atomics = fragment;
            let offer = Offer { report };
            assert_eq!(storage_stage_offer(Stage::Vertex, Some(&offer)).is_ok(), vertex);
            assert_eq!(storage_stage_offer(Stage::Fragment, Some(&offer)).is_ok(), fragment);
            assert!(storage_stage_offer(Stage::Compute, Some(&offer)).is_ok());
        }
    }
}

#[test]
fn private_writable_buffer_aliases_and_atomic_results_are_visible_on_vulkan() {
    use crate::gpu::{
        desc::{Resolved, Vsharp},
        native_frame::{draw::StageMem, issue::seam::{Arena, BufRef, fakes::NoImages}},
    };
    use translate::ResSpec;

    const BASE: u64 = 0x1000;
    const BEFORE: [u32; 4] = [11, 22, 33, 44];
    struct Memory;
    impl Arena for Memory {
        fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
            (range.base == BASE && range.len == 16).then_some(BufRef {
                buffer: vk::Buffer::null(), offset: 0, len: 16,
            }).ok_or("fixture_out_of_range")
        }
        fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.locate(range)?;
            for (bytes, word) in out.chunks_exact_mut(4).zip(BEFORE) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            Ok(())
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
    }

    let _lock = crate::gpu::native_frame::bindless::one_stream();
    if device::init().is_err() { return; }
    if storage_stage_offer(Stage::Fragment, crate::gpu::offer::current()).is_err() { return; }
    let mem = StageMem { arena: &Memory, images: &NoImages, sub: None, shaders: None };
    let vsharp = Vsharp::decode(&[BASE as u32, 0, 16, 3 << 28]);
    // MUBUF Table 99: write a dword through s[0:3], read it through s[4:7].
    // The second shader uses BUFFER_ATOMIC_ADD with GLC to return the old dword.
    let alias = [0x7e00_0281, 0xe070_000c, 0x8000_0000, 0xe030_000c, 0x8001_0000, 0xbf81_0000];
    let atomic = [0x7e00_0281, 0xe0c8_400c, 0x8000_0000, 0xbf81_0000];
    let mut prepared = Vec::new();
    let mut samplers = readback::SamplerCache::new(None);
    for (index, words, count) in [(0, &alias[..], 2), (1, &atomic[..], 1)] {
        let code = rdna::decode_native_program(words).unwrap();
        let regs = ComputeRegs { rsrc1: 0, rsrc2: (count * 4) << 1, num_thread: [1; 3] };
        let plan = analysis::analyze_native(&code, regs.user_sgprs() as u16, 0, &regs.seeds());
        let mut spec = native_spec(&regs, false, vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; count as usize]);
        spec.stage = Stage::Fragment;
        let resolved = vec![Resolved::Buffer(vsharp); count as usize];
        let graphics = GraphicsInputs::inputs(&code, &plan, &spec, &resolved, &mem, None).unwrap();
        let probe = execution_envelope(&code, &spec, &plan, Some(&graphics)).unwrap();
        let job = Job { code, words: words.to_vec(), plan, spec, user: [0; 32], probe,
            groups: [1; 3], draw: Draw::SINGLE, missing_users: 0, graphics: Some(graphics) };
        let at = At { queue: 0, submit: 0, seq: index, packet: 0 };
        match prepare(job, &mut samplers) {
            Ok(job) => prepared.push((job, vec![at])),
            Err("snapshot_host_heap_headroom_unproved" | "probe_stage_offer_unavailable") => return,
            Err(why) => panic!("private buffer case {index}: {why}"),
        }
    }
    let mut cost = Cost::default();
    Batch::create(device::ctx()).unwrap().run(&prepared, &mut cost).unwrap();
    assert_eq!(cost.submits, 1);
    for ((job, _), (read, tail)) in prepared.iter().zip([(1, 1u32), (44, 45)]) {
        let Observations::Complete(rows) = job.witness().unwrap() else { panic!("fixture overflowed"); };
        assert_eq!((rows[0].hits, rows[0].value), (1, read));
        let bytes: Vec<_> = job.assets.iter().filter_map(Bound::written_bytes).collect();
        let [(_, written)] = bytes.as_slice() else { panic!("expected one writable binding") };
        assert_eq!(&written[12..16], &tail.to_le_bytes());
    }
}
