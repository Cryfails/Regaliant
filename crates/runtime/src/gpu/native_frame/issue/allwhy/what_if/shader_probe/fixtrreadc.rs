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
