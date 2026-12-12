//! Dispatch-side fixtures feed the same producers as replay and validate canonical parity.

use super::*;
use crate::gpu::native_frame::{
    bindless, compute, issue::allwhy::what_if::{Outcome, Scope, wifcomp::{Check, Domain, Trace}},
};
use rdna::analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource, ScalarLoad};

pub(in crate::gpu::native_frame) fn fixtures(mut visit: impl FnMut(&Scope)) {
    packet_witnesses(&mut visit);
    recording_witnesses(&mut visit);
    store_witnesses(&mut visit);
    resource_witnesses(&mut visit);
    pointer_range_witnesses(&mut visit);
    gpu_only_global_placement_witnesses(&mut visit);
    joint_vsharp_alias_witnesses(&mut visit);
    sgpr_block_witnesses(&mut visit);
    table_witnesses(&mut visit);
    sampler_view_witnesses(&mut visit);
    argument_witnesses(&mut visit);
    snapshot_witnesses(&mut visit);
    crate::gpu::native_frame::issue::allwhy::what_if::table_readback::tests::table_readback_witnesses(&mut visit);
    compute::overwrite::tests::overwrite_witnesses(visit);
}

pub(in crate::gpu::native_frame) fn vsharp_range_seal_fixtures() -> (rdna::seal::WitnessBatch, Vec<rdna::seal::Input>) {
    use crate::gpu::desc::Vsharp;
    use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

    let mut batch = WitnessBatch::default();
    let mut expected = Vec::new();
    let cases = [
        (["fields_refused:wave32", "fields_refused:wave64"], 0, 1 << 30, false, true, false),
        (["linear_scalar:wave32", "linear_scalar:wave64"], 0, 3 << 28, true, true, true),
        (["linear_vector:wave32", "linear_vector:wave64"], 0, 3 << 28, false, true, true),
        (["addressing_refused:wave32", "addressing_refused:wave64"], 16 << 16 | 1 << 31, 0, false, false, false),
        (["swizzled_scalar:wave32", "swizzled_scalar:wave64"], 16 << 16 | 1 << 31, 0, true, false, true),
        (["swizzled_accepted:wave32", "swizzled_accepted:wave64"], 16 << 16 | 1 << 31, 0, false, true, true),
        (["swizzled_refused:wave32", "swizzled_refused:wave64"], 16 << 16 | 1 << 31, 3 << 28, false, true, false),
    ];
    for (classes, word1, word3, scalar, addressed, pass) in cases {
        for (class, wave64) in classes.into_iter().zip([false, true]) {
            let mut res = resource(ResKind::Buffer, constants(&vsharp(BUFFER, 20)));
            res.scalar = scalar;
            let words = [BUFFER as u32, (BUFFER >> 32) as u32 | word1, 20, word3];
            let v = Vsharp::decode(&words);
            let input = Input {
                row: RowKey { family: "wifcomp", owner: "compute/survey.rs::survey_resources",
                    check: "dispatch.resource.buffer_range", part: "0", prerequisite: "decoded V# or known global access" },
                scenario: "vsharp-range",
                class,
                occurrence: Occurrence { command: expected.len() as u64 + 1, version: 0, generation: 0 },
                run: Run::Fixture,
                provenance: Provenance::Varied { domain: "V# validity, native layout, addressing, scalar use and wave size",
                    representative: "descriptor and resource tuple", preserved: "independently decoded four-word descriptor" },
                device_offer: 0,
                specialization: if wave64 { "wave64" } else { "wave32" },
            };
            expected.push(input.clone());
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input);
            let result = compute::buffer_range_evaluated(&v, &res, addressed, wave64, (), &mut evaluation);
            assert_eq!(result.is_ok(), pass, "{class}");
            assert_eq!(result, compute::buffer_range(&v, &res, addressed, wave64));
        }
    }
    (batch, expected)
}

fn packet_witnesses(visit: &mut impl FnMut(&Scope)) {
    use crate::gpu::native_frame::reader::{CommandCtx, CommandHook};
    use parking_lot::Mutex;
    struct Decoded(Arc<Mutex<Scope>>);
    impl CommandHook for Decoded {
        fn command(&mut self, _: &CommandCtx<'_>) {}
        fn replay_dispatch_packet(&mut self, at: At, _: u32, regs: &Regs, packet: &Result<DispatchPacket, &'static str>) {
            compute::what_if_packet(at, regs, packet, Some([16; 3]), &mut self.0.lock());
        }
    }
    // Run both actual PM4 decoders, including each short-body partition.
    let scope = Arc::new(Mutex::new(Scope::default()));
    let host = Arc::new(SparseHost::new());
    let mut compute_base = pkt(op::SET_BASE, &[2, ARGS as u32, (ARGS >> 32) as u32]);
    compute_base[0] |= 2;
    let words = cat(&[
        pkt(op::DISPATCH_DIRECT, &[1, 1, 1, INITIATOR_COMPUTE_SHADER_EN]),
        pkt(op::DISPATCH_DIRECT, &[1, 1, 1]),
        pkt(op::DISPATCH_INDIRECT, &[ARGS as u32, (ARGS >> 32) as u32, INITIATOR_COMPUTE_SHADER_EN]),
        pkt(op::DISPATCH_INDIRECT, &[0]),
        // The PM4 length gate owns malformed lengths. The two-dword
        // graphics form reaches the actual decoder and refuses an unknown
        // base. A legal compute SET_BASE recovers that same packet form.
        pkt(op::SET_BASE, &[2, 0, 0]),
        pkt(op::DISPATCH_INDIRECT, &[0, INITIATOR_COMPUTE_SHADER_EN]),
        compute_base,
        pkt(op::DISPATCH_INDIRECT, &[0, INITIATOR_COMPUTE_SHADER_EN]),
    ]);
    host.put(MEM, &words);
    let mut reader = Reader::<allwhy::CollectWithWhatIf>::with_diagnostics("dispatch-witness", 1, true, host, Default::default());
    reader.enable_compute(Arc::new(AgcRegistry));
    reader.hook = Some(Box::new(Decoded(scope.clone())));
    reader.run(MEM, words.len() as u32);
    visit(&scope.lock());

    let mut scope = Scope::default();
    let mut regs = regs();
    let at = at();
    let mut d = direct_packet([16, 1, 1], INITIATOR_USE_THREAD_DIMENSIONS);
    // PARTIAL_TG_EN is a single bit. A nonzero partial count is separately
    // refused by the thread-count rule, whatever this bit holds.
    for enable in [0, INITIATOR_PARTIAL_TG_EN] {
        d.initiator = INITIATOR_COMPUTE_SHADER_EN | INITIATOR_USE_THREAD_DIMENSIONS | enable;
        compute::what_if_packet(at, &regs, &Ok(d.clone()), Some([16; 3]), &mut scope);
        assert_eq!(partial_tg_en_without_counts(d.initiator, &regs), enable != 0);
    }
    regs.unprove_addr(0xb000 + 4 * REG_NUM_THREAD_X);
    compute::what_if_packet(at, &regs, &Ok(d.clone()), Some([16; 3]), &mut scope);

    d.initiator = INITIATOR_COMPUTE_SHADER_EN | INITIATOR_USE_THREAD_DIMENSIONS;
    d.groups = Some([16, 1, 1]);
    for axis in 0..3 {
        regs.set(Space::Sh, REG_START_X + axis, u32::from(axis == 0) * 2);
        regs.set(Space::Sh, REG_NUM_THREAD_X + axis, if axis == 0 { 2 } else { 1 });
    }
    for (limit, passes) in [(7, false), (8, true)] {
        let max = [limit, 1, 1];
        compute::what_if_packet(at, &regs, &Ok(d.clone()), Some(max), &mut scope);
        assert_eq!(direct_launch([16, 1, 1], [2, 0, 0], d.initiator, [2, 1, 1], max).is_ok(), passes);
    }
    // Only X can contribute a nonzero base. Every effective local for an
    // unknown START is feasible iff it is below DIM. Compare all FULL values.
    for limit in [1, 7, 8, 16] {
        let max = [limit, 1, 1];
        regs.unprove_addr(0xb000 + 4 * REG_START_X);
        regs.unprove_addr(0xb000 + 4 * REG_NUM_THREAD_X);
        compute::what_if_packet(at, &regs, &Ok(d.clone()), Some(max), &mut scope);
        for word in 0..=u32::from(u16::MAX) {
            let local = word.max(1);
            if local < 16 {
                assert_eq!(direct_launch([16, 1, 1], [local, 0, 0], d.initiator, [word, 1, 1], max).is_ok(),
                    16u32.div_ceil(local) <= limit);
            }
        }
    }
    visit(&scope);
}

fn recording_witnesses(visit: &mut impl FnMut(&Scope)) {
    let regs = regs_for(READER_AT, TABLE);
    let d = direct_packet([4, 1, 1], 0);
    for (record, upload, launch) in [
        (None, None, None),
        (Some("vk_begin_failed"), None, None),
        (None, Some("sgpr_ring_full"), None),
        (None, None, Some("vk_descriptor_bind_failed")),
    ] {
        let setup = || {
            let mut t = rig(vec![]);
            t.rec.recording_error = record;
            t.gpu.lock().upload_error = upload;
            t.gpu.lock().dispatch_error = launch;
            t
        };
        let mut canonical = setup();
        let expected = canonical.dispatch(&d, hash_of(&READER), &regs);
        assert_eq!(expected, record.or(upload).or(launch).map_or(Verdict::Done, Verdict::Skip));

        let mut t = setup();
        let mut scope = Scope::default();
        let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes },
            &mut t.images, &t.store, &mut t.unrun);
        let verdict = t.c.dispatch_what_if(&at(), &d, hash_of(&READER), &regs, &mut cx, &mut Default::default(), &mut scope);
        assert_eq!(verdict, expected);
        assert_eq!(*t.gpu.lock(), *canonical.gpu.lock());
        assert_eq!(t.rec.log, canonical.rec.log);
        visit(&scope);
    }
    // Exercise the actual frame-end readback producer and forward its
    // native fence receipt just as the replay scheduler does.
    for error in [None, Some("vk_wait_failed")] {
        let mut t = rig(vec![]);
        t.c.watchdog.push(at());
        t.rec.read_error = error;
        let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes },
            &mut t.images, &t.store, &mut t.unrun);
        let (at, receipt) = t.c.read_watchdog(&mut cx).expect("one watchdog slot");
        assert_eq!(receipt, error.map_or(Ok(()), Err));
        let mut scope = Scope::default();
        scope.cp_readback_fence(at, Check::WatchdogFence, receipt);
        visit(&scope);
    }
}

use crate::gpu::native_pass::direct::store::compute::{self as stored, ComputeCapture, ComputeIndex};

struct Indexed(Arc<ComputeIndex>);

impl ComputeStore for Indexed {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        self.0.compute(id)
    }
    fn compute_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<CsProgram, &'static str> {
        self.0.compute_by_header(id, header)
    }
    fn compute_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<CsProgram, &'static str> {
        self.0.compute_for(id, specs, addresses)
    }
}

impl ShaderStore for Indexed {
    fn graphics(&self, _: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        Err(hole::STORE_MISS)
    }
    fn observe_compute(&self, id: &ComputeId, lookup: ComputeLookup<'_>) -> Result<CsProgram, &'static str> {
        match lookup {
            ComputeLookup::Id => self.compute(id),
            ComputeLookup::Header(header) => self.compute_by_header(id, header),
            ComputeLookup::Specs(specs, addresses) => self.compute_for(id, specs, addresses),
        }
    }
}

fn index_program(index: &mut ComputeIndex, code: &[u32], rsrc2: u32, local: [u32; 3], specs: &[ResSpec], recipe: bool) -> u64 {
    let capture = ComputeCapture::from_dispatch_registers(code, RSRC1_BASELINE, rsrc2, local).unwrap();
    let native = stored::lower_in(&capture, true, Some(specs), false).unwrap();
    let record = native.program.id();
    index.insert(&native.program, &native.resources).unwrap();
    index.set_object(record, ComputeObject { local_size: local, ..program(vec![]).object });
    if recipe {
        index.set_recipe(record, &native.recipe).unwrap();
    }
    capture.code_hash
}

fn observe_store(
    t: &mut Rig, shaders: &dyn ShaderStore, d: &DispatchPacket, id: u64, regs: &Regs, command: At,
    visit: &mut impl FnMut(&Scope),
) {
    let mut cx = Ctx::replay(Io { arena: &t.arena, rec: &mut t.rec, holes: &mut t.holes },
        &mut t.images, shaders, &mut t.unrun);
    let mut scope = Scope::default();
    let mut trace = Trace::<true>::new(Some(&mut scope), command);
    let mut evidence = allwhy::Evidence::default();
    t.c.observe(&command, d, id, regs, &mut cx, &mut evidence, &mut trace);
    let mut assumed = Scope::default();
    let mut trace = Trace::<true>::new(Some(&mut assumed), command);
    trace.assuming("identified_program_and_command_entry_inputs", |trace| {
        t.c.observe(&command, d, id, regs, &mut cx, &mut evidence, trace);
    });
    assert!(t.rec.log.is_empty());
    visit(&scope);
    visit(&assumed);
}

fn store_witnesses(visit: &mut impl FnMut(&Scope)) {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let d = direct_packet([1, 1, 1], 0);
    let code = [ENDPGM];
    // The same shader is compiled into the strict in-memory index under
    // more than one header. No binary is loaded and no store is written.
    let mut index = ComputeIndex::new();
    let id = index_program(&mut index, &code, RSRC2, LOCAL, &[], true);
    index_program(&mut index, &code, RSRC2, [2, 1, 1], &[], false);
    let index = Arc::new(index);
    let mut t = rig(vec![]);
    put(&mut t.arena.bytes, WRITER_AT, &code);
    t.c = SeamCompute::with_census(index.clone(), Box::new(FakeGpu(t.gpu.clone())));
    let shaders = Indexed(index);
    for word in [LOCAL[0], 2, 3, 0x1_0001] {
        let mut regs = regs_for(WRITER_AT, TABLE);
        regs.set(Space::Sh, REG_NUM_THREAD_X, word);
        observe_store(&mut t, &shaders, &d, id, &regs, at(), visit);
    }
    let mut regs = regs_for(WRITER_AT, TABLE);
    regs.unprove_addr(0xb000 + 4 * REG_NUM_THREAD_X);
    observe_store(&mut t, &shaders, &d, id, &regs, at(), visit);

    let mut index = ComputeIndex::new();
    let id = index_program(&mut index, &READER, RSRC2, LOCAL, &[raw_buffer()], true);
    let other = ResSpec::Buffer { format: 1, dst_sel: 0 };
    index_program(&mut index, &READER, RSRC2, LOCAL, &[other], true);
    let index = Arc::new(index);
    let mut t = rig(vec![]);
    t.c = SeamCompute::with_census(index.clone(), Box::new(FakeGpu(t.gpu.clone())));
    let shaders = Indexed(index);
    let regs = regs_for(READER_AT, TABLE);
    observe_store(&mut t, &shaders, &d, id, &regs, at(), visit);
    t.unrun.note(GuestRange { base: TABLE, len: 4 });
    observe_store(&mut t, &shaders, &d, id, &regs, at(), visit);
    let mut index = ComputeIndex::new();
    index_program(&mut index, &READER, RSRC2, LOCAL, &[other], true);
    index_program(&mut index, &READER, RSRC2, LOCAL, &[ResSpec::Buffer { format: 2, dst_sel: 0 }], true);
    let mut t = rig(vec![]);
    let index = Arc::new(index);
    t.c = SeamCompute::with_census(index.clone(), Box::new(FakeGpu(t.gpu.clone())));
    observe_store(&mut t, &Indexed(index), &d, id, &regs, at(), visit);

    // Independently vary register proof, stored binding count, source code
    // range, and the analysed program's ordering instructions.
    let mut t = rig(vec![]);
    let mut store = std::mem::take(&mut t.store);
    let id = hash_of(&READER);
    let gfx = At { queue: crate::gpu::GFX, ..at() };
    let d = direct_packet([1, 1, 1], INITIATOR_ORDERED_APPEND);
    observe_store(&mut t, &store, &d, id, &regs, gfx, visit);
    let mut mismatch = regs.clone();
    mismatch.set(Space::Sh, REG_NUM_THREAD_X, LOCAL[0] + 1);
    mismatch.unprove_addr(0xb000 + 4 * (REG_NUM_THREAD_X + 2));
    store.0.get_mut(&id).unwrap().bindings.clear();
    observe_store(&mut t, &store, &d, id, &mismatch, gfx, visit);
    observe_store(&mut t, &store, &d, id, &regs_for(MEM + 0x8000, TABLE), gfx, visit);
    let gws = [0xD800_0000 | 0x19 << 18 | 1 << 17, 0, ENDPGM];
    let (mut t, gws_id) = atomic_rig(&gws);
    let store = std::mem::take(&mut t.store);
    observe_store(&mut t, &store, &d, gws_id, &regs_for(WRITER_AT, TABLE + 0x800), gfx, visit);
    register_witnesses(visit);
}

fn register_witnesses(visit: &mut impl FnMut(&Scope)) {
    let mut p = program(vec![]);
    let mut scope = Scope::default();
    for f in FIELDS.iter().filter(|f| f.space == Space::Sh) {
        if !matches!(f.rule, FieldRule::Undefined | FieldRule::Unmodeled(_) | FieldRule::AtMost(_)
            | FieldRule::NoEffectWithoutTrap | FieldRule::Program) {
            continue;
        }
        let mut regs = regs();
        let traps = if f.rule == FieldRule::NoEffectWithoutTrap { &[0, rdna::translate::RSRC2_TRAP_PRESENT][..] } else { &[0][..] };
        for trap in traps {
            for value in 0..=(f.mask() >> f.lo) {
                let word = (regs.get(Space::Sh, f.index) & !(f.mask() | trap)) | (value << f.lo) | trap;
                regs.set(Space::Sh, f.index, word);
                compute::survey::what_if_register_fields(&mut scope, at(), &regs, Some(&p), INITIATOR_COMPUTE_SHADER_EN);
            }
        }
        regs.unprove_addr(f.address());
        compute::survey::what_if_register_fields(&mut scope, at(), &regs, Some(&p), INITIATOR_COMPUTE_SHADER_EN);
        visit(&scope);
        scope = Scope::default();
    }
    // GFX10.3 six-bit allocation field, both wave sizes, including relative access.
    for relative in [false, true] {
        p.vgprs = Ok(rdna::vgprs::Extent { fixed: 20, relative });
        p.rsrc1 = RSRC1_BASELINE | 5;
        for wave32 in [0, INITIATOR_W32] {
            let mut regs = regs();
            for value in 0..=rdna::vgprs::FIELD_MASK {
                regs.set(Space::Sh, REG_RSRC1, (RSRC1_BASELINE & !rdna::vgprs::FIELD_MASK) | value);
                compute::survey::what_if_register_fields(&mut scope, at(), &regs, Some(&p), INITIATOR_COMPUTE_SHADER_EN | wave32);
            }
            regs.unprove_addr(0xb000 + 4 * REG_RSRC1);
            compute::survey::what_if_register_fields(&mut scope, at(), &regs, Some(&p), INITIATOR_COMPUTE_SHADER_EN | wave32);
        }
    }
    visit(&scope);
}

fn resource(kind: ResKind, dwords: Vec<Prov>) -> Resource {
    Resource { kind, dwords, written: false, read: true, formatted: false, atomic: false, table: None,
        extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false }
}

fn constants(words: &[u32]) -> Vec<Prov> {
    words.iter().copied().map(Prov::Const).collect()
}

fn observe_resources(t: &mut Rig, plan: &Plan, regs: &Regs, slots: Option<&ComputeSlots>, visit: &mut impl FnMut(&Scope)) {
    observe_resources_in(t, None, plan, regs, slots, false, visit);
}

fn observe_resources_in(t: &mut Rig, arena: Option<&dyn Arena>, plan: &Plan, regs: &Regs, slots: Option<&ComputeSlots>,
    addressed: bool, visit: &mut impl FnMut(&Scope)) {
    let mut cx = Ctx::replay(Io { arena: arena.unwrap_or(&t.arena), rec: &mut t.rec, holes: &mut t.holes },
        &mut t.images, &t.store, &mut t.unrun);
    let (mut exact, mut assumed) = (Scope::default(), Scope::default());
    for (scope, proof) in [(&mut exact, None), (&mut assumed, Some("command_entry_descriptor_sources"))] {
        let mut trace = Trace::<true>::new(Some(scope), at());
        let mut observe = |trace: &mut Trace<'_, true>| {
            let mut evidence = Default::default();
            t.c.survey_resources::<true, true>(&at(), regs, &mut cx, plan, &[], &[], slots, 2, READER_AT,
                addressed, true, &mut Vec::new(), Some(&mut evidence), trace);
        };
        if let Some(proof) = proof {
            trace.assuming(proof, observe);
        } else {
            observe(&mut trace);
        }
    }
    visit(&exact);
    visit(&assumed);
}

fn record_pointer_low_write(t: &mut Rig, addr: u64) {
    writer_over(t, addr, 4);
    let verdict = t.dispatch(&direct_packet([1, 1, 1], 0), hash_of(&WRITER), &regs_for(WRITER_AT, TABLE + 0x800));
    assert_eq!(verdict, Verdict::Done);
}

fn pointer_range_witnesses(visit: &mut impl FnMut(&Scope)) {
    let regs = regs_for(READER_AT, ARGS);
    for (ptr, addr) in [
        (Ptr::Mem(Box::new(Ptr::User(0)), 0), ARGS),
        (Ptr::Buffer(Box::new(vsharp(ARGS, 16).map(Prov::Const)), 4), ARGS + 4),
    ] {
        let mut t = rig(vec![]);
        let bias = 4;
        let halves = [Prov::PtrLo(ptr.clone(), bias), Prov::PtrHi(ptr, bias)];
        let descriptor = resource(ResKind::Buffer, [Prov::Const(0), Prov::Const(0),
            halves[0].clone(), halves[1].clone()].into());
        let plan = Plan { resources: vec![descriptor], ..Default::default() };
        let branch = |pass| Outcome::Selector { taken: pass,
            route: if pass { "buffer_range_accepted" } else { "buffer_range_refused" } };

        // Hold the same high dword while exercising both carry classes
        // through the actual guest read and V# check. Only the low dword changes.
        let hi = (3 << 28) - 1;
        for (lo, pass) in [(0, false), (u32::MAX - 4, false), (u32::MAX - 3, true), (u32::MAX, true)] {
            put(&mut t.arena.bytes, addr, &[lo, hi]);
            let mut exact = false;
            observe_resources(&mut t, &plan, &regs, None, &mut |scope| {
                exact |= scope.native_outcomes(Check::BufferRange.rule(), 0).any(|outcome| outcome == branch(pass));
                visit(scope);
            });
            assert!(exact, "saved dwords must reach the deciding V# branch for low={lo:#x}");
        }

        // If the saved low dword is stale or the writer was skipped, the
        // partition may still read the held high dword. High = 3<<28-1
        // straddles the V# format guard, while high = 1<<30 cannot reach
        // a good word 3 on either side. The saved low dword is poison here.
        for (writer_ran, hi, pass) in [(true, hi, true), (false, hi, true), (true, 1 << 30, false)] {
            let mut partial = rig(vec![]);
            put(&mut partial.arena.bytes, addr, &[u32::MAX, hi]);
            if writer_ran {
                record_pointer_low_write(&mut partial, addr);
            } else {
                partial.unrun.note(GuestRange { base: addr, len: 4 });
            }
            observe_resources(&mut partial, &plan, &regs, None, &mut |scope| {
                assert!(scope.native_outcomes(Check::BufferRange.rule(), 0).any(|outcome|
                    matches!(outcome, Outcome::WifComp(Domain::BufferJointRange {
                        known: 3, sources: [0, 0, 2, 3], pass: actual, fail: true,
                    }) if actual == pass)));
                assert!(!scope.native_outcomes(Check::BufferRange.rule(), 0)
                    .any(|outcome| matches!(outcome, Outcome::Selector { .. })));
                visit(scope);
            });
        }

        let mut global = resource(ResKind::Global, halves.into());
        global.proven_extent = Some(4);
        let plan = Plan { resources: vec![global], ..Default::default() };
        let end = MEM + t.arena.bytes.len() as u64;
        // Bias makes each saved pointer resolve inside, outside or across
        // the real backing. With the same four-byte reach, an unaligned
        // base inside it still reaches the mapped branch.
        for (base, mapped) in [(BUFFER, true), (BUFFER + 1, true), (end - 4, true),
            (end - 3, false), (end, false), (MEM - 1, false)]
        {
            let raw = base - u64::from(bias);
            put(&mut t.arena.bytes, addr, &[raw as u32, (raw >> 32) as u32]);
            let mut exact = false;
            let route = if mapped { "global_pointer_mapped" } else { "global_pointer_unmapped" };
            let expected = Outcome::Selector { taken: mapped, route };
            observe_resources(&mut t, &plan, &regs, None, &mut |scope| {
                exact |= scope.native_outcomes(Check::BufferPlace.rule(), 1).any(|outcome| outcome == expected);
                visit(scope);
            });
            assert!(exact, "{base:#x} must reach the {route} branch of Arena::locate");
        }
        // An encoding failure is not evidence for the unmapped branch.
        put(&mut t.arena.bytes, addr, &[0, 1 << 16]);
        observe_resources(&mut t, &plan, &regs, None, &mut |scope| {
            assert!(scope.native_outcomes(Check::BufferPlace.rule(), 1).next().is_none());
            visit(scope);
        });
        put(&mut t.arena.bytes, addr, &[BUFFER as u32, (BUFFER >> 32) as u32]);
        record_pointer_low_write(&mut t, addr);
        // OneRun's DeviceRuns is a stub. Give the shadow a replay layout
        // that describes the same memory its lookup can actually place.
        let arena = PointerLookupArena::full_run(t.arena.bytes.clone());
        observe_resources_in(&mut t, Some(&arena), &plan, &regs, None, false, &mut |scope| {
            assert_global_lookups(scope, true, true);
            visit(scope);
        });
    }
}

struct PointerLookupArena {
    memory: OneRun,
    table: crate::gpu::native_frame::issue::arena::LiveTable,
    space: crate::gpu::native_frame::issue::arena::FrameSpace,
    runs: crate::gpu::native_frame::issue::arena::DeviceRuns,
    written: GuestRange,
}

impl PointerLookupArena {
    fn full_run(bytes: Vec<u8>) -> Self {
        use crate::gpu::native_frame::issue::arena::{DevRun, DeviceRuns, LiveTable, RangeSet, RunTable};
        let len = bytes.len() as u64;
        let mut live = RangeSet::default();
        live.add(MEM, MEM + len);
        let table = LiveTable::new(Arc::new(RunTable::new(vec![(MEM, len)])), live);
        let runs = DeviceRuns { version: 0, runs: Arc::new(vec![DevRun { start: MEM, end: MEM + len, dev: 0 }]) };
        Self { memory: OneRun { base: MEM, bytes, save_holes: vec![] }, table, space: Default::default(),
            runs, written: GuestRange { base: 0, len: 0 } }
    }
}

fn assert_global_lookups(scope: &Scope, mapped: bool, gap: bool) {
    let outcomes: Vec<_> = scope.native_outcomes(Check::BufferPlace.rule(), 1).collect();
    assert_eq!(outcomes.contains(&Outcome::Selector { taken: true, route: "global_pointer_mapped" }), mapped, "{outcomes:?}");
    assert_eq!(outcomes.contains(&Outcome::Selector { taken: false, route: "global_pointer_unmapped" }), gap, "{outcomes:?}");
    assert_eq!(outcomes.len(), usize::from(mapped) + usize::from(gap));
}

impl Arena for PointerLookupArena {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        use crate::gpu::native_frame::issue::arena::Place;
        let offset = match self.space.place_read(&self.table, r)? {
            Place::Run(_, offset) | Place::Space { offset, .. } => offset,
        };
        Ok(BufRef { buffer: vk::Buffer::null(), offset, len: r.len })
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.memory.read(r, out)
    }

    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.memory.save_hole(r)
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        crate::gpu::native_frame::guest::overlaps(self.written, r)
    }

    fn device_runs(&self) -> Option<crate::gpu::native_frame::issue::arena::DeviceRuns> {
        Some(self.runs.clone())
    }
}

fn gpu_only_global_placement_witnesses(visit: &mut impl FnMut(&Scope)) {
    use crate::gpu::native_frame::issue::arena::{DevRun, DeviceRuns, FrameSpace, LiveTable, RangeSet, RunTable};
    let mut t = rig(vec![]);
    let end = MEM + t.arena.bytes.len() as u64;
    let (gap_start, gap_end) = (MEM + 0x2800, MEM + 0x2900);
    let block = MEM + 0x10000;
    let written = GuestRange { base: block + 8, len: 16 };
    let mut space = FrameSpace::default();
    space.note_written(block, written);
    let runs = DeviceRuns { version: 0, runs: Arc::new(vec![
        DevRun { start: MEM, end: gap_start, dev: 0 },
        DevRun { start: gap_end, end: ARGS, dev: 0 },
        DevRun { start: ARGS, end, dev: 0 },
        DevRun { start: written.base, end: written.base + written.len, dev: 0 },
    ]) };
    let mut live = RangeSet::default();
    live.add(MEM, gap_start);
    live.add(gap_end, end);
    let table = LiveTable::new(Arc::new(RunTable::new(vec![(MEM, ARGS - MEM), (ARGS, end - ARGS)])), live);
    let mut arena = PointerLookupArena { memory: memory(vec![]), table, space, runs,
        written: GuestRange { base: ARGS, len: 4 } };
    let regs = regs_for(READER_AT, ARGS);
    let source = Ptr::Mem(Box::new(Ptr::User(0)), 0);
    let mut g = resource(ResKind::Global, vec![Prov::PtrLo(source.clone(), 4), Prov::PtrHi(source, 4)]);
    g.proven_extent = Some(4);

    for (hidden, hidden_len, pair, mapped, gap) in [
        // Same high word can name any in-run, frame-space, crossing, or
        // unmapped span. The held poison low word cannot select one.
        (ARGS, 4, [u32::MAX, (MEM >> 32) as u32], true, true),
        // Neither half is held. No stale byte constrains the address.
        (ARGS, 8, [u32::MAX, 1 << 16], true, true),
        // Only the high half is hidden; the residue after bias fits.
        (ARGS + 4, 4, [4, 0x12345678], true, true),
        // Only the FrameSpace written interval can resolve this residue.
        (ARGS + 4, 4, [written.base as u32 - 4, 0], true, true),
        (ARGS + 4, 4, [(written.base + written.len) as u32 - 7, 0], false, true),
        // Only the high half is hidden; the residue crosses a run end
        // even when it names the one mapped high-word class.
        (ARGS + 4, 4, [(ARGS - MEM - 7) as u32, 0], false, true),
        // A physically backed span can cross into a hole in the current frame.
        (ARGS + 4, 4, [gap_start as u32 - 7, 0], false, true),
        (ARGS, 4, [0, ((MEM >> 32) + 1) as u32], false, true),
        // A fixed invalid encoding never reaches the memory lookup.
        (ARGS, 4, [0, 1 << 16], false, false),
    ] {
        arena.written = GuestRange { base: hidden, len: hidden_len };
        put(&mut arena.memory.bytes, ARGS, &pair);
        let plan = Plan { resources: vec![g.clone()], ..Default::default() };
        observe_resources_in(&mut t, Some(&arena), &plan, &regs, None, false, &mut |scope| {
            assert_global_lookups(scope, mapped, gap);
            visit(scope);
        });
    }

    // The active declaration supplies the unknown global span. Its end
    // stays fixed across candidate bases. Cover a wholly backed declaration
    // and one crossing a device-buffer boundary into the next run.
    g.proven_extent = None;
    arena.written = GuestRange { base: ARGS, len: 4 };
    put(&mut arena.memory.bytes, ARGS, &[0, (MEM >> 32) as u32]);
    for (start, len, gap) in [(BUFFER, 16, false), (ARGS - 8, 16, true)] {
        let declaration = resource(ResKind::Buffer, constants(&vsharp(start, len)));
        let plan = Plan { resources: vec![g.clone(), declaration], ..Default::default() };
        observe_resources_in(&mut t, Some(&arena), &plan, &regs, None, true, &mut |scope| {
            assert_global_lookups(scope, true, gap);
            visit(scope);
        });
    }
    // The target's record count shares the GPU-written dword. Even with
    // the shader's fixed reach, a declaration could cut it short. A second
    // known declaration makes ambiguity observable if the first is omitted.
    g.proven_extent = Some(4);
    let mut unknown = constants(&vsharp(BUFFER, 16));
    unknown[2] = Prov::Mem(Ptr::User(0), 0);
    let plan = Plan { resources: vec![g.clone(), resource(ResKind::Buffer, unknown),
        resource(ResKind::Buffer, constants(&vsharp(BUFFER, 16)))], ..Default::default() };
    observe_resources_in(&mut t, Some(&arena), &plan, &regs, None, true, &mut |scope| {
        assert_global_lookups(scope, false, false);
        visit(scope);
    });

    g.proven_extent = None;
    let plan = Plan { resources: vec![g], ..Default::default() };
    observe_resources_in(&mut t, Some(&arena), &plan, &regs, None, true, &mut |scope| {
        assert_global_lookups(scope, false, false);
        visit(scope);
    });
}

fn joint_vsharp_alias_witnesses(visit: &mut impl FnMut(&Scope)) {
    let mut t = rig(vec![]);
    let mut regs = regs_for(READER_AT, ARGS);
    let root = Ptr::User(0);
    let address = Ptr::Pc(ARGS - READER_AT);
    let pointer = Ptr::Mem(Box::new(address), 0);
    // The raw lower word is read through a user SGPR. The bias sum reads
    // the very same bytes through a program-relative pointer. The write
    // removes both views of the low word, but the high dword is still held.
    put(&mut t.arena.bytes, ARGS, &[0, (3 << 28) - 1]);
    record_pointer_low_write(&mut t, ARGS);
    let dwords = vec![Prov::Mem(root, 0), Prov::Const(0x8004_0000),
        Prov::PtrLo(pointer.clone(), 4), Prov::PtrHi(pointer, 8)];
    let mut b = resource(ResKind::Buffer, dwords);
    b.proven_extent = Some(4);
    b.proven_voffset = 4;
    let plan = Plan { resources: vec![b], ..Default::default() };
    for classes in [1, 2] {
        observe_resources_in(&mut t, None, &plan, &regs, None, true, &mut |scope| {
            let domains = scope.native_outcomes(Check::BufferRange.rule(), 0).filter(|outcome| matches!(outcome,
                Outcome::WifComp(Domain::BufferJointRange { known: 2, pass: true, fail: true, .. }))).count();
            assert_eq!(domains, classes);
            visit(scope);
        });
        // Without the source SGPR's proof, include both additional-alias
        // and separate-address classes for the same two bias expressions.
        regs.unprove_addr(0xb000 + 4 * REG_USER_DATA);
    }
}

#[test]
fn proved_pointer_slot_refusal_precedes_vsharp_alias_and_carry_classes() {
    let regs = regs_for(READER_AT, ARGS);
    for (offset, may_vary) in [(8, true), (12, false), (9, false)] {
        let mut t = rig(vec![]);
        let ptr = Ptr::Buffer(Box::new(vsharp(ARGS, 16).map(Prov::Const)), offset);
        let descriptor = resource(ResKind::Buffer, vec![Prov::Const(0), Prov::Const(0),
            Prov::PtrLo(ptr.clone(), 4), Prov::PtrHi(ptr, 4)]);
        let plan = Plan { resources: vec![descriptor], ..Default::default() };
        put(&mut t.arena.bytes, ARGS + 8, &[u32::MAX, (3 << 28) - 1]);
        record_pointer_low_write(&mut t, ARGS + 8);
        let mut varied = false;
        observe_resources(&mut t, &plan, &regs, None, &mut |scope| {
            varied |= scope.survey_outcomes(Check::BufferRange.rule(), 0)
                .any(|outcome| matches!(outcome, Outcome::WifComp(Domain::BufferJointRange { .. })));
        });
        assert_eq!(varied, may_vary, "16-byte declaration, pointer offset {offset}");
    }
}

fn resource_witnesses(visit: &mut impl FnMut(&Scope)) {
    let mut t = rig(vec![]);
    let regs = regs_for(READER_AT, TABLE);
    let mut slots = ComputeSlots { sgpr: 0, res: vec![slot(0, 1, raw_buffer())], watchdog: None, bindings: 2 };
    let mut b = resource(ResKind::Buffer, constants(&vsharp(BUFFER, 64)));
    // Native buffers run both access forms. Buffer spec is constant across
    // every V# for a given raw/format-converting instruction form.
    for formatted in [false, true] {
        b.formatted = formatted;
        let plan = Plan { resources: vec![b.clone()], ..Default::default() };
        observe_resources(&mut t, &plan, &regs, Some(&slots), visit);
    }
    b.formatted = false;
    for select in 0..4 {
        for bad_type in [0, 1 << 30] {
            let mut words = vsharp(BUFFER, 64);
            words[3] = (select << 28) | bad_type;
            b.dwords = constants(&words);
            let plan = Plan { resources: vec![b.clone()], ..Default::default() };
            observe_resources(&mut t, &plan, &regs, Some(&slots), visit);
        }
    }
    // With the count absent and the other words held, both the raw/formatted
    // spec and NUM_RECORDS bound can still be checked by the actual producer.
    let mut words = constants(&vsharp(BUFFER, 64));
    words[2] = Prov::User(0);
    let mut unknown_count = regs.clone();
    unknown_count.unprove_addr(0xb000 + 4 * REG_USER_DATA);
    b.dwords = words;
    let plan = Plan { resources: vec![b.clone()], ..Default::default() };
    observe_resources(&mut t, &plan, &unknown_count, Some(&slots), visit);
    let mut unknown = unknown_count.clone();
    unknown.unprove_addr(0xb000 + 4 * (REG_USER_DATA + 1));
    for (sources, shape) in [([0, 1, 1], [0, 1, 1, 3]), ([0, 0, 1], [0, 0, 2, 3]), ([0, 1, 2], [0, 1, 2, 3])] {
        unknown.unprove_addr(0xb000 + 4 * (REG_USER_DATA + 2));
        let mut range = b.clone();
        range.dwords = vec![Prov::User(sources[0]), Prov::User(sources[1]), Prov::User(sources[2]), Prov::Const(3 << 28)];
        let plan = Plan { resources: vec![range], ..Default::default() };
        observe_resources(&mut t, &plan, &unknown, Some(&slots), &mut |scope| {
            let got = scope.native_outcomes(Check::BufferRange.rule(), 0).find_map(|outcome| match outcome {
                Outcome::WifComp(Domain::BufferJointRange { known, sources, pass, fail }) => Some((known, sources, pass, fail)),
                _ => None,
            }).unwrap();
            assert_eq!(got, (8, shape, true, true));
            visit(scope);
        });
    }
    // GFX10 select 3 under swizzling must pass the Mesa byte limit
    // and the RDNA2 record limit. This reach ends on its first dword.
    let mut swizzled = vsharp(BUFFER, 0);
    swizzled[1] |= (1 << 31) | (4 << 16);
    let mut bounded = b.clone();
    bounded.proven_extent = Some(4);
    bounded.proven_voffset = 4;
    for wide in [false, true] {
        let domain = compute::buffer_record_domain(&crate::gpu::desc::Vsharp::decode(&swizzled), &bounded, true, wide);
        assert_eq!(domain, Domain::BufferRecords { zero: true, first: Some(4) });
        for (count, pass) in [(0, true), (1, false), (3, false), (4, true), (5, true), (u32::MAX, true)] {
            swizzled[2] = count;
            let v = crate::gpu::desc::Vsharp::decode(&swizzled);
            assert_eq!(compute::buffer_range(&v, &bounded, true, wide).is_ok(), pass);
        }
    }
    for address in [BUFFER, MEM + 0x5000] {
        b.dwords = constants(&vsharp(address, 64));
        let plan = Plan { resources: vec![b.clone()], ..Default::default() };
        observe_resources(&mut t, &plan, &regs, Some(&slots), visit);
    }
    for address in [BUFFER, MEM + 0x5000, 1u64 << 48] {
        let regs = regs_for(READER_AT, address);
        let mut global = resource(ResKind::Global, vec![Prov::User(0), Prov::User(1)]);
        global.proven_extent = Some(4);
        let plan = Plan { resources: vec![global], ..Default::default() };
        observe_resources(&mut t, &plan, &regs, Some(&slots), &mut |scope| {
            let reached = scope.native_outcomes(Check::BufferPlace.rule(), 1).next();
            if address == 1u64 << 48 {
                assert!(reached.is_none(), "an encoding refusal must not witness memory placement");
            } else {
                let mapped = address == BUFFER;
                let route = if mapped { "global_pointer_mapped" } else { "global_pointer_unmapped" };
                assert!(matches!(reached,
                    Some(Outcome::Selector { taken, route: actual }) if taken == mapped && actual == route)
                    || reached == Some(Outcome::Assumed { pass: mapped, proof: "command_entry_descriptor_sources" }));
            }
            visit(scope);
        });
    }
    t.unrun.note(GuestRange { base: BUFFER, len: 4 });
    b.dwords = constants(&vsharp(BUFFER, 64));
    let plan = Plan { resources: vec![b], ..Default::default() };
    slots.res.clear();
    observe_resources(&mut t, &plan, &regs, Some(&slots), visit);

    let mut t = rig(vec![]);
    for address in [TABLE, MEM + 0x5000, 1u64 << 48] {
        let regs = regs_for(READER_AT, address);
        let descriptor = (0..4).map(|i| Prov::Mem(Ptr::User(0), 4 * i)).collect();
        let plan = Plan { loads: vec![ScalarLoad { ptr: Ptr::User(0), offset: 0, dwords: 1 }],
            resources: vec![resource(ResKind::Buffer, descriptor)], ..Default::default() };
        observe_resources(&mut t, &plan, &regs, Some(&slots), visit);
    }

    let mut t = rig(vec![]);
    let mut slots = slots;
    let mut mip = slot(0, 1, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false });
    mip.mips = true;
    slots.res = vec![mip];
    for base in 0..16 {
        for last in 0..16 {
            // T# Table 45: BASE_LEVEL and LAST_LEVEL are four-bit ranges.
            let words = [0, 0, 0, (9 << 28) | (last << 16) | (base << 12), 0, 0, 0, 0];
            let mut img = resource(ResKind::Image, constants(&words));
            img.written = true;
            img.read = base != 0;
            let plan = Plan { resources: vec![img], ..Default::default() };
            observe_resources(&mut t, &plan, &regs, Some(&slots), visit);
        }
    }

    let mut unknown_levels = regs.clone();
    unknown_levels.unprove_addr(0xb000 + 4 * REG_USER_DATA);
    let mut img = resource(ResKind::Image, constants(&[0, 0, 0, 9 << 28, 0, 0, 0, 0]));
    img.dwords[3] = Prov::User(0);
    img.written = true;
    img.read = false;
    let plan = Plan { resources: vec![img], ..Default::default() };
    observe_resources(&mut t, &plan, &unknown_levels, Some(&slots), visit);

    let mut slots = slots;
    t.images.survey_sampler_caps = Some(crate::gpu::native_pass::rres_sampler::SamplerCaps {
        mirror_once: true, max_lod_bias: 2.0, max_anisotropy: 16.0, anisotropy: true, non_seamless: false,
    });
    let sampler = slot(0, 1, ResSpec::Sampler);
    slots.res = vec![sampler];
    // All CLAMP_X encodings enter the same sampler decoder, with a fabricated
    // Vulkan feature report that offers mirror-once.
    for x in 0..8 {
        let plan = Plan { resources: vec![resource(ResKind::Sampler, constants(&[x, 0, 0, 0]))], ..Default::default() };
        observe_resources(&mut t, &plan, &regs, Some(&slots), visit);
    }
}

fn sgpr_block_witnesses(visit: &mut impl FnMut(&Scope)) {
    let mut scope = Scope::default();
    let mut trace = Trace::<true>::new(Some(&mut scope), at());
    let program = program(vec![]);
    let mut plan = Plan::default();
    while tr::sgpr_data_dwords(&plan) < tr::SGPR_UBO_MAX_DWORDS {
        plan.loads.push(ScalarLoad { ptr: Ptr::User(0), offset: 4 * plan.loads.len() as u32, dwords: 1 });
    }
    assert_eq!(tr::sgpr_data_dwords(&plan), tr::SGPR_UBO_MAX_DWORDS);
    assert!(compute::sgpr_block_fits(&plan, program.object.bindless, &mut trace));
    plan.loads.push(ScalarLoad { ptr: Ptr::User(0), offset: 4 * plan.loads.len() as u32, dwords: 1 });
    assert!(!compute::sgpr_block_fits(&plan, program.object.bindless, &mut trace));
    visit(&scope);
}

fn table_witnesses(visit: &mut impl FnMut(&Scope)) {
    let mut t = rig(vec![]);
    let regs = regs_for(READER_AT, TABLE);
    let mut table = resource(ResKind::ImageTable, constants(&[TABLE as u32, (TABLE >> 32) as u32]));
    table.proven_extent = Some(32);
    table.table = Some(0);
    let buffer = resource(ResKind::Buffer, constants(&vsharp(TABLE, 64)));
    for reach in [BackingReach::End(32), BackingReach::End(128)] {
        let mut plan = Plan { resources: vec![buffer.clone(), table.clone()], table_backings: vec![(1, 0, 0)],
            table_siblings: vec![(0, reach)], ..Default::default() };
        plan.table_grids.insert(0, 0);
        observe_resources(&mut t, &plan, &regs, None, visit);
    }
    t.arena.save_holes.push((GuestRange { base: TABLE, len: 4 }, "cpu_write_during_frame".into()));
    let mut plan = Plan { resources: vec![table], ..Default::default() };
    plan.table_grids.insert(0, 0);
    observe_resources(&mut t, &plan, &regs, None, visit);
    plan.resources[0].proven_extent = None;
    observe_resources(&mut t, &plan, &regs, None, visit);
}

fn sampler_view_witnesses(visit: &mut impl FnMut(&Scope)) {
    let mut plan = Plan::default();
    plan.inst_res.insert(0, (0, Some(1)));
    // S# Table 46, FORCE_DEGAMMA. The paired T# view can offer an sRGB twin,
    // or not. sampler_row_proof is the binding's native predicate.
    for srgb in [true, false] {
        let mut scope = Scope::default();
        let mut trace = Trace::<true>::new(Some(&mut scope), at());
        let result = compute::compare::sampler_row_proof_with(&plan, &[], &[srgb], 1,
            [1 << 20, 0, 0, 0], false, SampleUses::default(), |_| false, false, &mut trace);
        assert_eq!(result.is_ok(), srgb);
        visit(&scope);
    }
}

struct ArgumentArena {
    memory: OneRun,
    device_authored: bool,
    gpu: Option<BufRef>,
}

impl Arena for ArgumentArena {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        if range.base.checked_add(range.len).is_none() {
            return Err(hole::ARENA_GAP);
        }
        if range == (GuestRange { base: ARGS, len: 12 }) && let Some(gpu) = self.gpu {
            return Ok(gpu);
        }
        self.memory.locate(range)
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.memory.read(range, out)
    }

    fn save_hole(&self, range: GuestRange) -> Option<&str> {
        self.memory.save_hole(range)
    }

    fn what_if_byte(&self, addr: u64) -> Option<u8> {
        self.memory.bytes.get(usize::try_from(addr.checked_sub(MEM)?).ok()?).copied()
    }

    fn gpu_written(&self, range: GuestRange) -> bool {
        self.device_authored && (ARGS..ARGS + 12).contains(&range.base)
    }
}

fn argument_witnesses(visit: &mut impl FnMut(&Scope)) {
    for (address, len, skipped, start, domain) in [
        (ARGS, 12, false, 0, false),
        (ARGS, 12, true, 0, false),
        (ARGS, 12, false, 1, false),
        (ARGS, 12, false, 0, true),
        (ARGS, 8, false, 0, false),
        (MEM + 0x8000, 12, false, 0, false),
        (u64::MAX - 7, 12, false, 0, false),
    ] {
        let mut memory = memory(vec![]);
        put(&mut memory.bytes, ARGS, &[4, 9, 0]);
        let arena = ArgumentArena { memory, device_authored: domain, gpu: None };
        let mut rec = LogRec::default();
        let mut holes = HoleList::default();
        let io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let range = GuestRange { base: address, len };
        let d = DispatchPacket { groups: None, indirect: Some(range), initiator: INITIATOR_COMPUTE_SHADER_EN, predicated: false };
        let mut regs = regs_for(READER_AT, TABLE);
        for axis in 0..3 {
            regs.set(Space::Sh, REG_START_X + axis, if axis == 0 { start } else { 0 });
        }
        if skipped {
            regs.unprove_addr(0xb000 + 4 * (REG_START_X + 1));
        }
        let mut unrun = crate::gpu::native_frame::issue::seam::Unrun::default();
        if skipped { unrun.note(range); }
        let mut scope = Scope::default();
        compute::what_if_arguments(at(), &d, &regs, &io, &Imgs::default(), &unrun, Some([8; 3]), &mut scope);
        visit(&scope);
    }
}

fn snapshot_witnesses(visit: &mut impl FnMut(&Scope)) {
    use crate::gpu::native_frame::issue::{arena::Written, barrier::VkRecorder, seam::Unrun};
    let _stream = bindless::one_stream();
    crate::gpu::vk::init().expect("device for ordered snapshot witness");
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let c = crate::gpu::vk::ctx();
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let (buffer, memory) = c.device_buffer(12, usage).unwrap();
    let placed = BufRef { buffer, offset: 0, len: 12 };
    let arena = ArgumentArena { memory: super::memory(vec![]), device_authored: true, gpu: Some(placed) };
    let range = GuestRange { base: ARGS, len: 12 };
    let d = DispatchPacket { groups: None, indirect: Some(range),
        initiator: INITIATOR_COMPUTE_SHADER_EN | INITIATOR_FORCE_START_AT_000, predicated: false };
    let mut unrun = Unrun::default();
    unrun.note(range);
    let mut holes = HoleList::default();
    let mut scope = Scope::default();
    rec.cp_write(placed, &[4, 9, 0]).unwrap();
    let io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    compute::what_if_arguments(at(), &d, &regs_for(READER_AT, TABLE), &io, &Imgs::default(), &unrun, Some([8; 3]), &mut scope);
    rec.cp_fill(placed, u32::MAX).unwrap();
    rec.submit_wait().unwrap();
    scope.fence();
    visit(&scope);

    let mut rec = LogRec::default();
    let io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
    let mut scope = Scope::default();
    compute::what_if_arguments(at(), &d, &regs_for(READER_AT, TABLE), &io, &Imgs::default(), &unrun, Some([8; 3]), &mut scope);
    visit(&scope);
    unsafe {
        c.device.destroy_buffer(buffer, None);
        c.device.free_memory(memory, None);
    }
}
