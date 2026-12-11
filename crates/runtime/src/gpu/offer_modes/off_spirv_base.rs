//! WhatIf Off translates a lookup shader exactly as the base build did. The
//! golden digests below were measured by running this file at rperf-fixrangem
//! (4d6d99df, the base of the readback tests); this tip must produce the same
//! bytes. The programs are the table-lookup fixtures of the readback tests: an
//! SMEM load of a T# by byte offset and an image_load through it (RDNA2 ISA,
//! SMEM and MIMG), in the compute stage and in both graphics stages.

use crate::gpu::native_pass::direct::store::{compute::{ComputeRegs, native_spec}, computevk::{table_probe_words, table_probe_words_for_draw}};
use rdna::{analysis::ResKind, translate as tr};

/// FNV-1a over the little-endian bytes of every word, with the word count.
fn digest(words: &[u32]) -> (usize, u64) {
    let hash = words.iter().flat_map(|word| word.to_le_bytes()).fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    (words.len(), hash)
}

/// (words, FNV-1a) of the ordinary translation at 4d6d99df: compute, vertex, fragment.
const BASE: [(usize, u64); 3] = [
    (0x1275, 0x53b87e5e2bd0e0c3),
    (0x159b, 0xd48e58aaa10de322),
    (0x13fe, 0xe49eeab4464c918b),
];

fn program(stage: tr::Stage) -> (Vec<rdna::Inst>, rdna::analysis::Plan, tr::Spec) {
    let op = rdna::tables::MIMG.iter().find(|(_, name)| name.split('/').next() == Some("image_load")).unwrap().0;
    let load = (0x3c << 26) | (u32::from(op) << 18) | (0xf << 8) | (1 << 3);
    let mut words = vec![0xf40c_0200, 0x0400_0000, 0xbf8c_c07f, load, (4 << 8) | (2 << 16)];
    if stage != tr::Stage::Compute {
        // A second lookup, as the graphics fixture has.
        words.extend([0xbf8c_c07f, load, (4 << 8) | (2 << 16)]);
    }
    if stage == tr::Stage::Vertex {
        // v_mov_b32 v0..v2, 0; v_mov_b32 v3, 1.0; exp pos0 done.
        words.extend([0x7e00_0280, 0x7e02_0280, 0x7e04_0280, 0x7e06_02f2, 0xf800_08cf, 0x0302_0100]);
    }
    words.push(0xbf81_0000);
    let code = rdna::decode_native_program(&words).unwrap();
    let regs = ComputeRegs { rsrc1: 0, rsrc2: (4 << 1) | (1 << 7), num_thread: [1; 3] };
    let plan = rdna::analysis::analyze_native(&code, 4, 0, &Default::default());
    let resources = plan.resources.iter().map(|res| match res.kind {
        ResKind::Global => tr::ResSpec::Global,
        ResKind::ImageTable => tr::ResSpec::Image { dim: tr::ImageDim::D2, class: tr::NumClass::Float, depth: false },
        kind => panic!("unexpected table resource {kind:?}"),
    }).collect();
    let mut spec = native_spec(&regs, false, resources);
    spec.stage = stage;
    spec.bindless = true;
    spec.addresses = true;
    if stage != tr::Stage::Compute {
        spec.sgpr_pc = Some(tr::sgpr_pc_offset(stage));
        spec.clip_planes = stage == tr::Stage::Vertex;
    }
    (code, plan, spec)
}

#[test]
fn whatif_off_translation_equals_the_base_build() {
    // The golden is a hash of translated words: read no device modes.
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut seen = Vec::new();
    for (stage, base) in [tr::Stage::Compute, tr::Stage::Vertex, tr::Stage::Fragment].into_iter().zip(BASE) {
        let (code, plan, spec) = program(stage);
        let off = crate::gpu::offer_modes::translate_stage(&code, &plan, &spec).unwrap().spirv;
        let actual = digest(&off);
        eprintln!("OFF_TRANSLATION {stage:?} {actual:#x?}");
        seen.push((stage, actual, base));
        // Building the WhatIf variant first must not change what Off emits.
        let probed = if stage == tr::Stage::Compute { table_probe_words(&code, &spec).map(|(words, ..)| words) }
            else { table_probe_words_for_draw(&code, &spec, tr::TableProbeDrawIndex::Single).map(|(words, ..)| words) };
        if let Ok(probed) = probed {
            assert_ne!(digest(&probed), actual, "{stage:?}: the WhatIf variant is separate code");
        }
        assert_eq!(digest(&crate::gpu::offer_modes::translate_stage(&code, &plan, &spec).unwrap().spirv), actual, "{stage:?}");
    }
    for (stage, actual, base) in seen {
        assert_eq!(actual, base, "{stage:?}: WhatIf Off differs from the base build");
    }
}
