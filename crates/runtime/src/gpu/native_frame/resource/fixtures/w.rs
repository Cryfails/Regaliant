use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    live_ring::LookupResults,
    resolve::validation::{SLOT_WORDS, SUCCESS},
    resource::{
        Batch, BindingProof, Input, LookupTicket, LookupValidity, Operation, TableVersion, Timeline,
    },
    ring::CODE_DESC_GPU_IMAGE_UNREGISTERED,
};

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
    index.retire(&ticket).unwrap();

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
    index.retire(&retry).unwrap();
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
