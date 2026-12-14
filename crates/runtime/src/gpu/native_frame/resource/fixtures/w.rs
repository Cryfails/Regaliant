use crate::gpu::native_frame::{
    bindless::{Key, KeyIndex, Purpose, Value},
    compute::{At, GuestRange},
    live_ring::LookupResults,
    resolve::validation::{GuardWrites, IndirectKind, SLOT_WORDS, SUCCESS},
    resource::{
        Access, Batch, BindingProof, Dependency, Input, LookupTicket, LookupValidity, Operation,
        Phase, QueueOrder, TableVersion, Timeline,
    },
    ring::{CODE_DESC_GPU_IMAGE_UNREGISTERED, CODE_DESC_GPU_SAMPLER_UNREGISTERED},
    submit::{Stop, pending::ReadRefusal},
};

struct Completed<'a>(&'a [Batch]);

impl QueueOrder for Completed<'_> {
    fn phase(&self, batch: Batch) -> Result<Phase, Stop> {
        Ok(if self.0.contains(&batch) {
            Phase::Completed
        } else {
            Phase::Submitted
        })
    }

    fn dependency(&self, _: Operation, _: Access) -> Result<Dependency, Stop> {
        unreachable!("the fixture supplies lookup versions selected by T")
    }

    fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> {
        unreachable!("lookup collection and retirement never submit or wait")
    }

    fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> {
        unreachable!("this fixture checks the result before publishing")
    }
}

fn header(ticket: &LookupTicket, count: u32, binding: u32, code: u32) -> [u32; 5] {
    [
        ticket.generation as u32,
        (ticket.generation >> 32) as u32,
        count,
        binding,
        code,
    ]
}

/// Feed the exact guard result ABI to the live index. The fixture is offline
/// and leaves Vulkan execution and the live publisher to the combined check.
#[test]
fn gap_failed_device_input() {
    let at = At {
        queue: 4,
        submit: 8,
        packet: 12,
        seq: 16,
    };
    let batch = Batch {
        timeline: Timeline::Queue(4),
        value: 20,
    };
    let resolver = Operation {
        at,
        batch,
        recording: 24,
        ordinal: 1,
    };
    let consumer = Operation {
        ordinal: 2,
        ..resolver
    };
    let producer = At {
        queue: 2,
        submit: 5,
        packet: 6,
        seq: 7,
    };
    let producer_op = Operation {
        at: producer,
        batch: Batch {
            timeline: Timeline::Queue(2),
            value: 19,
        },
        recording: 21,
        ordinal: 1,
    };
    let inputs = [
        Input {
            producer: at,
            bytes: GuestRange { base: 32, len: 4 },
            op: None,
            version: None,
        },
        Input {
            producer,
            bytes: GuestRange { base: 64, len: 32 },
            op: Some(producer_op),
            version: None,
        },
    ];
    let tables = [TableVersion {
        table: 3,
        generation: 27,
        owner: producer_op,
    }];
    let mut index = LookupResults::new(SLOT_WORDS + inputs.len());
    let (ticket, start) = index.reserve(resolver, consumer, &inputs, &tables).unwrap();
    let proof = BindingProof::Dynamic(ticket.clone());
    let permit = |index: &LookupResults| proof.permit(Some(index.result(&ticket).unwrap()));
    assert_eq!(permit(&index), Err("lookup_pending"));
    assert_eq!(ticket.tables.as_ref(), &tables);
    assert_eq!(
        index
            .reserve(resolver, consumer, &inputs, &tables)
            .unwrap_err(),
        "lookup_capacity",
    );

    let failed = header(&ticket, 2, 1, CODE_DESC_GPU_IMAGE_UNREGISTERED);
    assert_eq!(
        index.finish(&ticket, &failed[..4]),
        Err("lookup_incomplete")
    );
    assert_eq!(
        index.finish(&ticket, &header(&ticket, 1, 1, SUCCESS)),
        Err("lookup_incomplete")
    );
    assert_eq!(permit(&index), Err("lookup_pending"));
    index.finish(&ticket, &failed).unwrap();
    let LookupValidity::Failed {
        binding,
        dependency,
        why,
    } = &index.result(&ticket).unwrap().validity
    else {
        panic!("the original input did not survive the failed lookup");
    };
    assert_eq!((*binding, *why), (1, "desc_gpu_image_unregistered"));
    assert_eq!(dependency.producer, producer);
    assert_eq!(dependency.op, Some(producer_op));
    assert_eq!(dependency.bytes, inputs[1].bytes);
    // Image writes and completed CPU effects both require this exact permit.
    assert_eq!(permit(&index), Err("desc_gpu_image_unregistered"));
    index
        .finish(&ticket, &header(&ticket, 2, 2, SUCCESS))
        .unwrap();
    assert_eq!(permit(&index), Err("desc_gpu_image_unregistered"));
    let completed = Completed(&[batch]);
    index.retire_completed(&ticket, &completed).unwrap();

    let retried_consumer = Operation {
        ordinal: 4,
        ..consumer
    };
    let retried_resolver = Operation {
        ordinal: 3,
        ..resolver
    };
    let (retry, reused) = index
        .reserve(retried_resolver, retried_consumer, &inputs, &tables)
        .unwrap();
    assert_eq!(start, reused);
    assert_ne!(ticket.generation, retry.generation);
    assert_eq!(
        index.finish(&retry, &failed),
        Err("lookup_stale_or_invalid")
    );
    assert!(index.result(&ticket).is_err());
    index
        .finish(&retry, &header(&retry, 2, 2, SUCCESS))
        .unwrap();
    let retry_proof = BindingProof::Dynamic(retry.clone());
    let permit = retry_proof
        .permit(Some(index.result(&retry).unwrap()))
        .unwrap();
    assert_eq!(permit.check(consumer), Err("lookup_wrong_consumer"));
    assert_eq!(permit.check(retried_consumer), Ok(()));
    index.retire_completed(&retry, &completed).unwrap();
    let (unwritten, _) = index.reserve(resolver, consumer, &inputs, &tables).unwrap();
    index
        .finish(&unwritten, &header(&unwritten, 2, 1, 0))
        .unwrap();
    assert!(matches!(
        &index.result(&unwritten).unwrap().validity,
        LookupValidity::Failed { binding: 1, dependency, why: "lookup_incomplete" }
            if dependency.op == Some(producer_op)
    ));
    assert_eq!(
        BindingProof::Prepared(consumer)
            .permit(None)
            .unwrap()
            .check(consumer),
        Ok(())
    );
}

#[test]
fn gap_failed_device_input_guard_module_builds() {
    use crate::gpu::native_frame::resolve::validation::shader;
    use rspirv::{dr::load_words, spirv::Op};

    let code = shader().unwrap();
    let module = load_words(&code).unwrap();
    let instructions: Vec<_> = module.functions[0]
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .collect();
    assert!(
        instructions
            .iter()
            .any(|inst| inst.class.opcode == Op::LoopMerge)
    );
    assert_eq!(
        instructions
            .iter()
            .filter(|inst| inst.class.opcode == Op::Store)
            .count(),
        10
    );
}

/// W's part of the combined T/Q/W fixture. Match the versions and purposes
/// chosen by the resolver, then feed the guard's readback ABI to the real
/// result index. T and Q supply the Vulkan lifetime and actual comparison.
#[test]
fn gap_failed_device_input_concurrent_comparison() {
    use rdna::kernels::RESOLVE_KEY_DWORDS;

    let op = |queue, value| Operation {
        at: At {
            queue,
            submit: value,
            packet: 1,
            seq: value,
        },
        batch: Batch {
            timeline: Timeline::Queue(queue as usize),
            value,
        },
        recording: value,
        ordinal: 1,
    };
    let owner = op(0, 1);
    let before = TableVersion {
        table: 3,
        generation: 8,
        owner,
    };
    let replacement = TableVersion {
        generation: 9,
        owner: op(1, 2),
        ..before
    };
    let image = Key::tsharp(&[19; 8], Purpose::DepthRead);
    let ordinary = Key::ssharp(&[3 << 12, 0, 0, 0], false, None);
    let compare = Key {
        purpose: Purpose::CompareSampler,
        ..ordinary
    };
    let mut old_words = [0; 8 * RESOLVE_KEY_DWORDS as usize];
    let mut old_keys = KeyIndex {
        mem: &mut old_words,
    };
    let put = |table: &mut KeyIndex<'_>, key, index, live: &mut u32| {
        table
            .insert(
                &key,
                Value {
                    index,
                    binding: 4,
                    dim: 0,
                    class: 0,
                    layout_ok: 1,
                },
                live,
            )
            .unwrap();
    };
    let mut live = 0;
    put(&mut old_keys, image, 4, &mut live);
    put(&mut old_keys, ordinary, 5, &mut live);
    put(&mut old_keys, compare, 6, &mut live);

    let older_resolver = op(2, 3);
    let older = Operation {
        ordinal: 2,
        ..older_resolver
    };
    let newer_resolver = op(3, 3);
    let newer = Operation {
        ordinal: 2,
        ..newer_resolver
    };
    let input = |version: TableVersion, bytes| Input {
        producer: version.owner.at,
        bytes,
        op: Some(version.owner),
        version: None,
    };
    let image_bytes = GuestRange { base: 128, len: 32 };
    let sampler_bytes = GuestRange { base: 192, len: 16 };
    let span = SLOT_WORDS + 2;
    let mut results = LookupResults::new(2 * span);
    let (old_ticket, old_slot) = results
        .reserve(
            older_resolver,
            older,
            &[input(before, image_bytes), input(before, sampler_bytes)],
            &[before, before],
        )
        .unwrap();
    assert_eq!(old_slot, 0);

    // The replacement has a different depth view and an ordinary sampler.
    // The ordinary sampler cannot prove the missing comparison selection.
    let mut new_words = [0; 8 * RESOLVE_KEY_DWORDS as usize];
    let mut new_keys = KeyIndex {
        mem: &mut new_words,
    };
    let mut live = 0;
    put(&mut new_keys, image, 7, &mut live);
    put(&mut new_keys, ordinary, 5, &mut live);
    assert_eq!(old_keys.get(&image).unwrap().index, 4);
    assert_eq!(new_keys.get(&image).unwrap().index, 7);
    assert_eq!(old_keys.get(&ordinary), new_keys.get(&ordinary));
    assert_eq!(old_keys.get(&compare).unwrap().index, 6);
    assert_eq!(new_keys.get(&compare), None);

    let (new_ticket, new_slot) = results
        .reserve(
            newer_resolver,
            newer,
            &[
                input(replacement, image_bytes),
                input(replacement, sampler_bytes),
            ],
            &[replacement, replacement],
        )
        .unwrap();
    assert_eq!(new_slot, span);
    let new_complete = Completed(&[newer.batch]);
    assert_eq!(
        results.ready_words(&new_ticket, &new_complete),
        Ok(Some(span..2 * span))
    );
    assert_eq!(results.ready_words(&old_ticket, &new_complete), Ok(None));
    assert_eq!(
        results.retire_completed(&old_ticket, &new_complete),
        Err("lookup_pending")
    );

    let failure = header(&new_ticket, 2, 1, CODE_DESC_GPU_SAMPLER_UNREGISTERED);
    results.finish(&new_ticket, &failure).unwrap();
    assert!(matches!(&results.result(&new_ticket).unwrap().validity,
        LookupValidity::Failed { binding: 1, dependency, why: "desc_gpu_sampler_unregistered" }
            if dependency.op == Some(replacement.owner) && dependency.bytes == sampler_bytes));
    let old_proof = BindingProof::Dynamic(old_ticket.clone());
    let new_proof = BindingProof::Dynamic(new_ticket.clone());
    assert_eq!(
        old_proof.permit(Some(results.result(&old_ticket).unwrap())),
        Err("lookup_pending")
    );
    assert_eq!(
        new_proof.permit(Some(results.result(&new_ticket).unwrap())),
        Err("desc_gpu_sampler_unregistered")
    );

    let old_complete = Completed(&[older.batch]);
    assert_eq!(
        results.ready_words(&old_ticket, &old_complete),
        Ok(Some(0..span))
    );
    results
        .finish(&old_ticket, &header(&old_ticket, 2, 2, SUCCESS))
        .unwrap();
    let old_result = results.result(&old_ticket).unwrap();
    assert_eq!(
        old_proof.permit(Some(old_result)).unwrap().check(older),
        Ok(())
    );
    assert_eq!(
        new_proof.permit(Some(old_result)),
        Err("lookup_stale_or_invalid")
    );
    let mut wrong_table = old_ticket.clone();
    wrong_table.tables = [replacement, replacement].as_slice().into();
    assert!(matches!(
        results.result(&wrong_table),
        Err("lookup_stale_or_invalid")
    ));
    results
        .retire_completed(&old_ticket, &old_complete)
        .unwrap();
    results
        .retire_completed(&new_ticket, &new_complete)
        .unwrap();
}

#[test]
fn gap_failed_device_input_resolver_jobs_write_distinct_outcomes() {
    use rdna::kernels::*;
    use rspirv::{dr::Operand, dr::load_words, spirv::Op};

    let address = 0x1_0010_0000u64;
    let mut writes = GuardWrites::new(
        address,
        3,
        Some(2),
        IndirectKind::Dispatch,
        [16, 8, 4],
        false,
    );
    let mut job = [0; RESOLVE_JOB_DWORDS as usize];
    job[..2].copy_from_slice(&[JOB_IMAGE, 8]);
    let mut sampler = job;
    sampler[..2].copy_from_slice(&[JOB_SAMPLER, 4]);
    sampler[7] = Purpose::Sampler as u32 | (Purpose::CompareSampler as u32) << 8;
    assert_eq!(
        writes.encode_binding(1, &mut sampler),
        Err("lookup_sampler_purpose_unproven")
    );
    sampler[7] = Purpose::CompareSampler as u32;
    let mut args = [0; RESOLVE_JOB_DWORDS as usize];
    args[0] = JOB_ARGS;
    args[ARGS_SRC as usize] = 0x1000;
    args[ARGS_FORM as usize] = ARGS_FORM_DISPATCH;
    args[ARGS_COUNT as usize] = 2;
    args[ARGS_LOCAL as usize..][..3].copy_from_slice(&[8, 8, 1]);
    args[ARGS_LIMITS as usize..][..3].copy_from_slice(&[32, 4, 8]);
    assert_eq!(
        writes.encode_arguments(&mut args),
        Err("lookup_unproven_device_arguments")
    );
    args[ARGS_COUNT as usize] = 1;
    args[ARGS_FLAGS as usize] = ARGS_TAIL_WORD;
    assert_eq!(
        writes.encode_arguments(&mut args),
        Err("lookup_unproven_device_arguments")
    );
    args[ARGS_FLAGS as usize] = 0;
    assert_eq!(
        writes.encode_binding(2, &mut job),
        Err("lookup_arguments_require_own_outcome")
    );
    assert_eq!(
        writes.encode_binding(3, &mut job),
        Err("lookup_binding_out_of_range")
    );
    writes.encode_binding(0, &mut job).unwrap();
    assert_eq!(
        writes.encode_binding(0, &mut sampler),
        Err("lookup_outcome_already_encoded")
    );
    writes.encode_binding(1, &mut sampler).unwrap();
    writes.encode_arguments(&mut args).unwrap();

    let addr = |words: &[u32]| u64::from(words[0]) | (u64::from(words[1]) << 32);
    assert_eq!(addr(&job[14..16]), address + 4 * SLOT_WORDS as u64);
    assert_eq!(addr(&sampler[14..16]), addr(&job[14..16]) + 4);
    assert_eq!(sampler[7], Purpose::CompareSampler as u32);
    assert_eq!(addr(&args[78..80]), addr(&job[14..16]) + 8);
    assert_eq!(&args[14..16], &[0, 0]);
    assert_eq!(addr(&args[2..4]), address + 20);
    assert_eq!(&args[ARGS_LIMITS as usize..][..3], &[16, 4, 4]);

    // The ordinary resolver and observation variants have their old ABI.
    // The guarded resolver's final physical store selects its success marker
    // or the existing refusal code. Its input is the encoded outcome pointer.
    let regular = load_words(&desc_resolve()).unwrap();
    let guarded = load_words(&desc_resolve_guarded()).unwrap();
    let physical = |module: &rspirv::dr::Module| {
        module
            .functions
            .last()
            .unwrap()
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter(|i| i.class.opcode == Op::Store && i.operands.len() == 4)
            .count()
    };
    assert_eq!(physical(&guarded), physical(&regular) + 1);
    let instructions: Vec<_> = guarded
        .functions
        .last()
        .unwrap()
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .collect();
    let store = instructions
        .iter()
        .rev()
        .find(|i| i.class.opcode == Op::Store && i.operands.len() == 4)
        .unwrap();
    let Operand::IdRef(code) = store.operands[1] else {
        panic!("missing outcome value")
    };
    let decision = instructions
        .iter()
        .find(|i| i.result_id == Some(code))
        .unwrap();
    assert_eq!(decision.class.opcode, Op::Select);
    let Operand::IdRef(success) = decision.operands[2] else {
        panic!("missing success arm")
    };
    let constant = guarded
        .types_global_values
        .iter()
        .find(|i| i.result_id == Some(success))
        .unwrap();
    assert_eq!(
        (constant.class.opcode, constant.operands.as_slice()),
        (Op::Constant, &[Operand::LiteralBit32(SUCCESS)][..])
    );
}
