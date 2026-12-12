use super::{field_seal::{Field, native_field, trial_field}, *};
use crate::gpu::native_frame::compute::At;
use rdna::seal::{Outcome, Run, WitnessBatch};

pub(crate) fn stage_field_fixtures() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let mut check = |field, expected| {
        assert_eq!(native_field(field), expected);
        assert_eq!(trial_field(&mut batch, Run::Fixture, at, field, true), expected);
        assert_eq!(trial_field(&mut batch, Run::Fixture, at, field, false), expected);
    };
    for legacy in 0..256 {
        for primgen in [0, VGT_STAGES_PRIMGEN_EN] {
            check(Field::VertexLegacy(legacy | primgen), legacy & VGT_STAGES_LEGACY == 0 && primgen != 0);
        }
    }
    check(Field::PixelEnable(0), false);
    for bit in 8..48 {
        check(Field::PixelEnable(1u64 << bit), true);
    }
    let layouts = folded();
    for (pins, choices, free) in [
        (&layouts.vertex, &layouts.vertex_choices, pixel_free_fields(false)),
        (&layouts.pixel, &layouts.pixel_choices, pixel_free_fields(false)),
        (&layouts.pixel, &layouts.pixel_choices, pixel_free_fields(true)),
    ] {
        for pin in pins {
            let mask = pin_mask(pin, free);
            let want = pin.want;
            check(Field::Pin { word: want, mask, want }, true);
            check(Field::Pin { word: want ^ !mask, mask, want }, true);
            for bit in 0..32 {
                let bit = 1 << bit;
                check(Field::Pin { word: want ^ bit, mask, want }, mask & bit == 0);
            }
        }
        for choice in choices {
            for value in 0..=choice.mask {
                check(Field::Choice { accepted: choice.values, value }, choice.values.contains(&value));
            }
        }
    }
    for pos in 0..4 {
        check(Field::SamplePosition(pos << 16), pos == 0 || pos == 2);
    }
    for coverage in 0..2 {
        check(Field::SampleCoverage(coverage << 14), coverage == 0);
    }
    for held in [0, 0x8000_0000, u32::MAX] {
        check(Field::InputEnable(held, held), true);
        for bit in 0..32 {
            check(Field::InputEnable(held, held ^ (1 << bit)), held & (1 << bit) == 0);
        }
    }
    assert!(batch.events().any(|(event, _, _)| event.outcome() == Outcome::Pass));
    assert!(batch.events().any(|(event, _, _)| event.outcome() == Outcome::Fail));
    batch
}

pub(crate) fn stage_plan_fixtures() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    // RDNA2 ISA MUBUF buffer_load_dword and buffer_load_format_x;
    // the table form uses SMEM s_buffer_load_dwordx8 then MIMG image_load.
    let programs: &[(&[u32], u16)] = &[
        (&[END_PGM], 0),
        (&[0xe030_000c, 0x8000_0000, END_PGM], 4),
        (&[0xe030_000c, 0x8000_0000, END_PGM], 0),
        (&[0xe000_000c, 0x8000_0000, END_PGM], 4),
        (&[0xf000_0f08, 4 << 8 | 2 << 16, END_PGM], 16),
        (&[
            0xf40c_0200, 0x0400_0000, 0xbf8c_c07f, 0xf000_0f08, 4 << 8 | 2 << 16,
            0xe030_000c, 0x8000_0000, END_PGM,
        ], 4),
    ];
    for &(words, users) in programs {
        let code = NativeStages::<super::super::images::NoDiag>::decode_words(
            words.to_vec(), content_hash(words),
        ).unwrap();
        let plan = Arc::new(rdna::analysis::analyze_native(&code.insts, users, 0, &Default::default()));
        let expected = plan.errors.is_empty();
        let (off, _) = NativeStages::<super::super::images::NoDiag>::finish_plan_checked(&code, 0, plan.clone());
        let (sealed, _) = NativeStages::<super::super::images::NoDiag>::finish_plan_with(&code, 0, plan, |field| {
            let exact = trial_field(&mut batch, Run::Fixture, at, field, false);
            assert_eq!(exact, trial_field(&mut batch, Run::Fixture, at, field, true));
            exact
        }, native_format_plan);
        assert_eq!(off.is_ok(), expected);
        assert_eq!(sealed.is_ok(), expected);
        if let (Ok(off), Ok(sealed)) = (off, sealed) {
            assert_eq!(off.formats, sealed.formats);
            assert_eq!(off.images.len(), sealed.images.len());
            assert_eq!(off.table_layouts.len(), sealed.table_layouts.len());
            assert_eq!(off.fmt.is_ok(), sealed.fmt.is_ok());
        }
    }
    batch
}

pub(crate) fn stage_flow_fixtures() -> WitnessBatch {
    use super::super::regs::Space;

    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let mut check = |field, expected| {
        assert_eq!(native_field(field), expected);
        assert_eq!(trial_field(&mut batch, Run::Fixture, at, field, false), expected);
        assert_eq!(trial_field(&mut batch, Run::Fixture, at, field, true), expected);
    };
    let versions: Vec<_> = (0..4).map(|bits| {
        let mut regs = Regs::unwritten();
        for offset in 0..2 {
            if bits & (1 << offset) != 0 {
                regs.set(Space::Sh, PS_PGM_LO + offset, 7);
                regs.set(Space::Sh, PS_USER_DATA + offset, 11);
            }
        }
        regs
    }).collect();
    for (bits, regs) in versions.iter().enumerate() {
        for lo in [PS_PGM_LO, ES_PGM_LO] {
            check(Field::ProgramHalves { regs, lo }, lo == PS_PGM_LO && bits == 3);
        }
        check(Field::UserCount { regs, rsrc: PS_PGM_LO }, bits & 1 != 0);
        for count in 0..=2 {
            check(Field::UserBlock { regs, base: PS_USER_DATA, count }, bits & ((1 << count) - 1) == (1 << count) - 1);
        }
    }
    for kind in [StageKind::Vertex, StageKind::Fragment] {
        check(Field::StageVertex(kind), kind == StageKind::Vertex);
        check(Field::StageFragment(kind), kind == StageKind::Fragment);
        check(Field::FinishVertex(kind), kind == StageKind::Vertex);
    }
    for seen in [None, Some((1, 0)), Some((2, 0)), Some((2, 1))] {
        check(Field::ProgramStable { seen, hash: 1, frame: 1 }, seen != Some((2, 0)));
    }
    let empty = [compute::empty_image_table(0x1000, cs_refusal::IMAGE_TABLE_EXTENT)];
    check(Field::EmptyTable(&[]), false);
    check(Field::EmptyTable(&empty), true);
    for (previous, hash) in [(1, 1), (2, 1)] {
        assert!(field_seal::first_frame_trial(&mut batch, Run::Fixture, at, previous, hash, 1));
    }
    batch
}

pub(crate) fn stage_domain_proofs() -> [crate::seal_audit::DomainProof<'static>; 1] {
    use crate::seal_audit::{Direction, DomainProof};
    const CLASSES: &[(&str, &str)] = &[("same_frame", "same_digest"), ("same_frame", "changed_digest")];

    fn prove(classes: &[(&str, &str)], premises: &str) -> bool {
        classes == CLASSES && premises == field_seal::FIRST_FRAME_PREMISE
            && [0, 1, u64::MAX].into_iter().all(|frame| {
                [(0, 0), (0, u64::MAX)].into_iter().all(|(previous, hash)| {
                    native_field(Field::ProgramStable { seen: Some((previous, frame)), hash, frame })
                })
            })
            && !native_field(Field::ProgramStable { seen: Some((0, 0)), hash: 1, frame: 1 })
    }

    [DomainProof {
        row: field_seal::FIRST_FRAME_ROW,
        direction: Direction::PassesForAll,
        predicate: "translation.field.program_stable",
        branch: "translation.field.program_stable.pass",
        source: "stagedecode::Book and code_changed",
        premises: field_seal::FIRST_FRAME_PREMISE,
        classes: CLASSES,
        exclusion: "the refusal requires first_seen < frame, which is false at equality for either digest relation",
        test: "first_frame_program_proof",
        executable: prove,
        earlier_stop: None,
        stop_inputs: &[],
    }]
}

pub(crate) fn stage_lowering_fixtures() -> WitnessBatch {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let modes = crate::gpu::offer_modes::current();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let mut batch = WitnessBatch::default();
    let spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
    // RDNA2 ISA: ordinary S_ENDPGM and ordered pixel completion.
    for (word, expected) in [(END_PGM, true), (0xbf9e_0000, false)] {
        let code = rdna::decode_native_program(&[word]).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
        let inputs = lowering_seal::Inputs { modes, code: &code, plan: &plan, spec: &spec };
        let sealed = lowering_seal::observed_lowering(&mut batch, Run::Fixture, at, inputs, |_| {});
        assert_eq!(sealed.is_ok(), expected);
        assert_eq!(lower_stage(&code, &plan, &spec).is_ok(), expected);
    }
    batch
}

pub(crate) fn stage_outcome_fixtures() -> WitnessBatch {
    use outcome_seal::*;
    use rdna::seal::{Evaluation, Provenance};

    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let exact = Provenance::Exact { facts: "known fixture stage inputs" };
    let varied = Provenance::Varied {
        domain: "native vertex layout and pixel ordered-mode fields",
        representative: "source-defined register encoding",
        preserved: "program, unaffected registers and open device offer",
    };
    let modes = &crate::gpu::offer_modes::Modes::NONE;
    let stages: NativeStages = NativeStages::with_device(false, DeviceFacts::default());
    for (vertex, pins, rows) in [
        (true, &folded().vertex, &INTERFACE_E[..2]),
        (false, &folded().pixel, &INTERFACE_E[2..]),
    ] {
        let base = iface_baseline().proven_for_test();
        let mut changed = base.clone();
        let pin = pins.iter().find(|p| p.mask != 0 && p.addr != VGT_SHADER_STAGES_EN).unwrap();
        let (space, index) = Regs::resolve(pin.addr).unwrap();
        changed.set(space, index, base.by_addr(pin.addr) ^ (pin.mask & pin.mask.wrapping_neg()));
        for (&key, (regs, success)) in rows.iter().flat_map(|key| {
            [(key, (&base, true)), (key, (&changed, false))]
        }) {
            let interface = |regs: &Regs, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]| {
                scenario(&mut batch, Run::Fixture, at, key, exact.clone(),
                    |evaluation| adopt_interface(evaluation, regs, pins, choices, free))
            };
            let got = if vertex {
                stages.adopt_vertex_registers(regs, None, &mut Evaluation::off(), vertex_legacy_stages, interface)
            } else {
                stages.adopt_pixel_registers::<false, false, _, _>(
                    regs, modes, &mut Evaluation::off(), &mut Evaluation::off(),
                    pixel_seal::NativePixel, interface, |_, info| native_mrt_class(info), pixel_pops, |_, _, _| {}, || false,
                )
            };
            let native = if vertex { stages.vertex_spec(regs, None) } else { stages.pixel_spec_with(regs, modes) };
            assert_eq!(got, native);
            assert_eq!(batch.events().last().unwrap().0.outcome(),
                if success { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail });
        }
    }
    for &key in PROGRAM_E {
        for (words, expected) in [(&[END_PGM][..], true), (&[0xf000_0f08][..], false)] {
            use super::super::issue::seam::fakes::{NoImages, OneRun};
            use super::object_fixture::{Header, ShaderFixture};
            let program = 0x1000;
            let stages: ShaderFixture<super::super::images::NoDiag> =
                ShaderFixture::new(program, words, Header::Registered, DeviceFacts::default());
            let arena = OneRun { base: program, bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(), save_holes: Vec::new() };
            let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
            let lookup = stages.inspect_object(program).unwrap().1;
            let code = stages.observe_program(&mem, program, lookup).map_err(failed);
            let got = scenario(&mut batch, Run::Fixture, at, key, exact.clone(),
                |evaluation| adopt_program(evaluation, code));
            assert_eq!(got.is_ok(), expected);
        }
    }
    // RDNA2 EXP POS0 and POS1. POS1 needs a layout from PA_CL_VS_OUT_CNTL.
    let positions = [0xf800_08cf, 0x0302_0100, 0xf800_08df, 0x0302_0100, END_PGM];
    let code = rdna::decode_native_program(&positions).unwrap();
    let device = DeviceFacts::default();
    let stages: NativeStages = NativeStages::with_device(false, device);
    for (rows, provenance) in [(VERTEX_OUTPUT_E, exact.clone()), (VERTEX_OUTPUT_V, varied.clone())] {
        for &key in rows {
            for word in [0, 1, 1 << 21 | 1 << 18] {
                let mut regs = Regs::default();
                let (space, index) = Regs::resolve(PA_CL_VS_OUT_CNTL).unwrap();
                regs.set(space, index, word);
                let mut spec = stages.common_spec(StageKind::Vertex);
                let result = scenario(&mut batch, Run::Fixture, at, key, provenance.clone(),
                    |evaluation| stages.finish_vertex_output(&regs, &code, &mut spec, evaluation, vs_out_spec));
                assert_eq!(result, vs_out_spec(&code, word, &stages.device));
                assert!(spec.clip_planes);
                if let Ok(layout) = result {
                    assert_eq!(spec.vs_out, layout);
                }
            }
        }
    }
    let base = iface_baseline().proven_for_test();
    let (space, register) = Regs::resolve(DB_SHADER_CONTROL).unwrap();
    for interlock in [false, true] {
        let stages: NativeStages = NativeStages::with_device(false, DeviceFacts {
            pixel_interlock: interlock, ..DeviceFacts::default()
        });
        for field in 0..32 {
            let mut regs = base.clone();
            let word = (regs.by_addr(DB_SHADER_CONTROL) & !((3 << 16) | (7 << 20)))
                | ((field & 3) << 16) | ((field >> 2) << 20);
            regs.set(space, register, word);
            let before = batch.events().count();
            let result = stages.adopt_pixel_registers::<false, false, _, _>(
                &regs, modes, &mut Evaluation::off(), &mut Evaluation::off(),
                pixel_seal::NativePixel, native_pixel_interface, |_, info| native_mrt_class(info),
                |word, interlock| scenario(&mut batch, Run::Fixture, at, POPS_FORM_V[0], varied.clone(),
                    |evaluation| adopt_pops_form(evaluation, word, interlock)),
                |_, _, _| {}, || false,
            );
            assert_eq!(result, stages.pixel_spec_with(&regs, modes));
            assert_eq!(batch.events().count(), before + 1);
        }
    }
    for field in 0..8 {
        let mut regs = base.clone();
        for slot in 0..8 {
            let addr = CB_COLOR0_INFO + CB_COLOR_STRIDE * slot;
            let (space, register) = Regs::resolve(addr).unwrap();
            let word = (regs.by_addr(addr) & !(7 << 8)) | (((field + slot) & 7) << 8);
            regs.set(space, register, word);
        }
        let result = stages.adopt_pixel_registers::<false, false, _, _>(
            &regs, modes, &mut Evaluation::off(), &mut Evaluation::off(),
            pixel_seal::NativePixel, native_pixel_interface, |slot, info| mrt_class_trial(&mut batch, Run::Fixture, at, slot, info),
            pixel_pops, |_, _, _| {}, || false,
        );
        assert_eq!(result, stages.pixel_spec_with(&regs, modes));
        for (slot, target) in result.unwrap().mrt.iter().enumerate() {
            assert_eq!(target.class, match (field as usize + slot) & 7 { 4 => 2, 5 => 1, _ => 0 });
        }
    }
    batch
}

pub(crate) fn stage_resource_fixtures() -> WitnessBatch {
    use super::super::issue::seam::fakes::OneRun;
    use outcome_seal::*;
    use rdna::seal::Provenance;
    use rdna::analysis::{Ptr, ScalarLoad};

    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let exact = Provenance::Exact { facts: "known fixture operands through the native resolver" };
    let varied = Provenance::Varied {
        domain: "MUBUF formatted load controls LDS and TFE",
        representative: "one of the four LDS/TFE combinations",
        preserved: "buffer descriptor provenance and all other opcode fields",
    };
    let plan = Plan { loads: vec![ScalarLoad { ptr: Ptr::User(0), offset: 0, dwords: 1 }], ..Plan::default() };
    let absent = OneRun { base: 0x1000, bytes: Vec::new(), save_holes: Vec::new() };
    let present = OneRun { base: 0x1000, bytes: 42u32.to_le_bytes().to_vec(), save_holes: Vec::new() };
    for (arena, available) in [(&present, true), (&absent, false)] {
        let guest = Guest {
            arena, stale: &Default::default(), unrun: None, blanket: false,
            log: None, sub: None, lax: None, watch: (),
        };
        let result = NativeStages::<super::super::images::NoDiag>::sgpr_block(&guest, &plan, &[0x1000, 0], 0, None);
        for &key in PAYLOAD_E {
            let got = scenario(&mut batch, Run::Fixture, at, key, exact.clone(),
                |evaluation| adopt_payload(evaluation, result.clone(), |_| (None, true)).0);
            assert_eq!(got.is_ok(), available);
        }
    }
    // The exact read failed before the replay adopted the replacement.
    // Its pending refusal must disappear, even though the replacement passes.
    let guest = Guest {
        arena: &absent, stale: &Default::default(), unrun: None, blanket: false,
        log: None, sub: None, lax: None, watch: (),
    };
    let replacement = Guest { arena: &present, ..guest };
    let count = batch.events().count();
    let read = |guest| NativeStages::<super::super::images::NoDiag>::sgpr_block(guest, &plan, &[0x1000, 0], 0, None);
    let (result, replaced) = scenario(&mut batch, Run::Fixture, at, PAYLOAD_E[0], exact.clone(),
        |evaluation| adopt_payload(evaluation, read(&guest), |exact| {
            assert!(exact.is_err());
            (Some(read(&replacement)), false)
        }));
    assert!(replaced && result.is_ok());
    assert_eq!(batch.events().count(), count);

    let facts = Facts {
        spec_resources: Vec::new(), resources: Vec::new(), gpu: Vec::new(),
        sgpr: Ok(SgprBlock { words: Vec::new(), loads: Vec::new() }),
        reads: Vec::new(), stood: Vec::new(),
    };
    for lds in [0, 1 << 16] {
        for tfe in [0, 1 << 23] {
            let words = [0xe000_000c | lds, 0x8000_0000 | tfe, END_PGM];
            let code = NativeStages::<super::super::images::NoDiag>::decode_words(words.to_vec(), content_hash(&words)).unwrap();
            let Ok(planned) = NativeStages::<super::super::images::NoDiag>::make_plan(&code, 4, 0) else { continue; };
            let native = |insts: &[rdna::Inst], plan: &Plan, vertex| native_format_plan(insts, plan, vertex);
            for &key in FORMAT_V {
                let (observed, _) = NativeStages::<super::super::images::NoDiag>::finish_plan_with(
                    &code, 0, planned.plan.clone(), native_field, |insts, plan, vertex| {
                        scenario(&mut batch, Run::Fixture, at, key, varied.clone(),
                            |evaluation| adopt_format_plan(evaluation, insts, plan, vertex)).map(Arc::new)
                    },
                );
                assert_eq!(observed.unwrap().fmt.is_ok(), planned.fmt.is_ok());
                assert_eq!(native(&code.insts, &planned.plan, false).err(), planned.fmt.as_ref().err().copied());
            }
            for &key in FORMAT_E {
                let native = |spec: &mut Spec| native_specs(&planned, &facts, spec);
                let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
                let expected = native(&mut spec.clone());
                let observed = native_specs_with_format(&planned, &facts, &mut spec, |planned| {
                    scenario(&mut batch, Run::Fixture, at, key, exact.clone(),
                        |evaluation| adopt_format(evaluation, planned))
                });
                assert_eq!(observed, expected);
            }
            // A valid formatted plan needs real buffer specifications
            // later in native_specs. Only exercise its early format refusal here.
            if planned.fmt.is_err() {
                for &key in RESOURCE_SPEC_E {
                    let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
                    let got = scenario(&mut batch, Run::Fixture, at, key, exact.clone(),
                        |evaluation| adopt_resource_spec(evaluation, &planned, &facts, &mut spec));
                    assert_eq!(got.err(), planned.fmt.as_ref().err().copied());
                }
            }
        }
    }
    let words = [END_PGM];
    let code = NativeStages::<super::super::images::NoDiag>::decode_words(words.to_vec(), content_hash(&words)).unwrap();
    let plan = NativeStages::<super::super::images::NoDiag>::make_plan(&code, 0, 0).unwrap();
    for &key in RESOURCE_SPEC_E {
        let mut spec = common_spec_of(&DeviceFacts::default(), StageKind::Fragment);
        assert_eq!(scenario(&mut batch, Run::Fixture, at, key, exact.clone(),
            |evaluation| adopt_resource_spec(evaluation, &plan, &facts, &mut spec)), Ok(()));
    }
    let images = [(0, translate::MimgFacts { dims: [1].into_iter().collect(), ..Default::default() })];
    for &key in IMAGE_FORM_E {
        for (dim, pass) in [(ImageDim::D2, true), (ImageDim::D3, false)] {
            let mut resources = [ResSpec::Image { dim, class: NumClass::Float, depth: false }];
            let got = scenario(&mut batch, Run::Fixture, at, key, exact.clone(),
                |evaluation| adopt_image_form(evaluation, &mut resources, &images, 0));
            assert_eq!(got.is_ok(), pass);
        }
    }
    batch
}

pub(crate) fn stage_decode_cache_fixtures() -> WitnessBatch {
    use super::super::issue::seam::fakes::OneRun;
    use super::object_fixture::{Header, ShaderFixture};
    use outcome_seal::*;
    use rdna::seal::Provenance;
    let mut batch = WitnessBatch::default();
    let at = At { queue: 0, submit: 1, seq: 0, packet: 0 };
    let exact = Provenance::Exact { facts: "fixture program bytes and cache identity" };
    let words = [END_PGM];
    let program = 0x1000;
    let arena = OneRun { base: program, bytes: END_PGM.to_le_bytes().to_vec(), save_holes: Vec::new() };
    let mut stages: ShaderFixture<super::super::images::NoDiag> =
        ShaderFixture::new(program, &words, Header::Headerless, DeviceFacts::default());
    let lookup = stages.registry.lookup(program);
    stages.read_program(&arena, program, lookup).unwrap();
    for (bytes, expected) in [(&words[..], true), (&[0xbf80_0000, END_PGM][..], false)] {
        let key = content_hash(bytes);
        let got = scenario(&mut batch, Run::Fixture, at, DECODE_CACHE_E[0], exact.clone(),
            |evaluation| adopt_decode_cache(evaluation, &stages.decoded, key, bytes));
        assert_eq!(got.is_some(), stages.cached_observed_code(key, bytes).is_some());
        assert_eq!(got.is_some(), expected);
    }
    batch
}
