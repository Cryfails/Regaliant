use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Provenance, RowKey, Run};

use super::compute::At;

pub(super) struct Site {
    pub(super) row: RowKey<'static>,
    kind: &'static str,
    class: &'static str,
}

pub(super) struct Context {
    run: Run,
    at: Option<At>,
    device_offer: u64,
}

pub(super) trait TracePolicy: EvaluationPolicy {
    type Trace<'a>;

    fn entry<'a>(
        trace: &'a mut Self::Trace<'_>, site: &'static Site, label: impl FnOnce() -> (&'static str, &'static str),
        version: impl FnOnce() -> u64,
    ) -> Evaluation<'a, Self>;
}

pub(super) struct Trace<'a, P: TracePolicy>(P::Trace<'a>);

impl<'a> Trace<'a, rdna::seal::On> {
    pub(super) fn new(batch: &'a mut rdna::seal::WitnessBatch, run: Run, at: Option<At>, device_offer: u64) -> Self {
        Self((batch, Context { run, at, device_offer }))
    }
}

impl Trace<'_, rdna::seal::Off> {
    #[inline(always)]
    pub(super) fn off(_: &mut ()) -> Self {
        Self(())
    }
}

impl<P: TracePolicy> Trace<'_, P> {
    #[inline(always)]
    pub(super) fn entry(
        &mut self, site: &'static Site, version: impl FnOnce() -> u64,
    ) -> Evaluation<'_, P> {
        self.named_entry(site, || ("fixcompc", site.class), version)
    }

    #[inline(always)]
    pub(super) fn named_entry(
        &mut self, site: &'static Site, label: impl FnOnce() -> (&'static str, &'static str),
        version: impl FnOnce() -> u64,
    ) -> Evaluation<'_, P> {
        P::entry(&mut self.0, site, label, version)
    }
}

impl TracePolicy for rdna::seal::Off {
    type Trace<'a> = ();

    #[inline(always)]
    fn entry<'a>(
        _: &'a mut (), _: &'static Site, _: impl FnOnce() -> (&'static str, &'static str), _: impl FnOnce() -> u64,
    ) -> Evaluation<'a, Self> {
        Evaluation::off()
    }
}

impl TracePolicy for rdna::seal::On {
    type Trace<'a> = (&'a mut rdna::seal::WitnessBatch, Context);

    fn entry<'a>(
        (batch, context): &'a mut Self::Trace<'_>, site: &'static Site,
        label: impl FnOnce() -> (&'static str, &'static str), version: impl FnOnce() -> u64,
    ) -> Evaluation<'a, Self> {
        Evaluation::<rdna::seal::On>::begin(batch, || {
            let (command, generation) = context.at.map_or((0, 0), |at| (at.cmd(), at.submit));
            let (scenario, class) = label();
            let provenance = match (context.run, site.kind) {
                (_, "G") => Provenance::Device {
                    offer: context.device_offer,
                    observation: "native Vulkan recorder operation",
                },
                (Run::Fixture, "V") => Provenance::Varied {
                    domain: site.row.prerequisite,
                    representative: class,
                    preserved: "native fixture varies the selected operand only",
                },
                (Run::Fixture, "P") => Provenance::Premise {
                    missing: site.row.prerequisite,
                    preserved: "native fixture supplies the inputs at the consumer boundary",
                },
                _ => Provenance::Exact { facts: site.row.prerequisite },
            };
            Input {
                row: site.row,
                scenario,
                class,
                occurrence: Occurrence {
                    command,
                    version: version(),
                    generation,
                },
                run: context.run,
                provenance,
                device_offer: context.device_offer,
                specialization: site.row.prerequisite,
            }
        })
    }
}

const fn site(owner: &'static str, check: &'static str, prerequisite: &'static str, kind: &'static str) -> Site {
    Site { row: RowKey { family: "wifcomp", owner, check, part: "0", prerequisite }, kind, class: "operands" }
}

pub(super) static UNIFORM_BYTE: Site = site(
    "fillproof.rs::uniform_byte", "dispatch.proof.fill_byte",
    "identified clean fill proof or fixed word under fill premises", "V",
);

pub(super) static PROGRAM_END: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.end",
    "identified decoded fill program", "E",
);
pub(super) static PROGRAM_OPCODE: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.opcode",
    "each decoded instruction", "E",
);
pub(super) static PROGRAM_MODIFIERS: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.modifiers",
    "V_MOV_B32 or V_LSHL_ADD_U32", "E",
);
pub(super) static PROGRAM_LINEAR: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.linear",
    "V_LSHL_ADD_U32", "E",
);
pub(super) static PROGRAM_STORES: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.stores",
    "each store or program terminator", "E",
);
pub(super) static PROGRAM_FORM: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.form",
    "one typed store", "E",
);
pub(super) static PROGRAM_INDEX: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.index",
    "store with a supported MUBUF form", "E",
);
pub(super) static PROGRAM_DATA: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.data",
    "each stored component", "E",
);
pub(super) static PROGRAM_DESCRIPTOR: Site = site(
    "fillproof.rs::prove", "dispatch.proof.fill.program.descriptor",
    "store descriptor operand", "E",
);
pub(super) static USER_DESCRIPTOR: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.user_descriptor",
    "known operands of fill shape", "P",
);
pub(super) static USER_VALUES: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.user_values",
    "known operands of fill shape", "P",
);
pub(super) static SWIZZLE: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.swizzle",
    "known operands of fill shape", "V",
);
pub(super) static ADDRESSING: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.addressing",
    "known operands of fill shape", "V",
);
pub(super) static OOB: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.oob",
    "known operands of fill shape", "V",
);
pub(super) static FILL_FORMAT: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.format",
    "known operands of fill shape", "V",
);
pub(super) static FILL_STRIDE: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.stride",
    "known operands of fill shape", "V",
);
pub(super) static FILL_GROUP_SIZE: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.group_size",
    "known operands of fill shape", "V",
);
pub(super) static FILL_GROUP_ID: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.group_id",
    "known operands of fill shape", "V",
);
pub(super) static FILL_FLOAT_WORD: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.float",
    "known operands of fill shape", "V",
);
pub(super) static TOPOLOGY: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.topology",
    "known operands of fill shape", "E",
);
pub(super) static COMPONENTS: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.components",
    "known operands of fill shape", "V",
);
pub(super) static NONEMPTY: Site = site(
    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.empty",
    "known operands of fill shape", "V",
);

pub(super) static WRITE_ALIGNMENT: Site = site(
    "issue/sched.rs::flush_pending", "cp.write.alignment",
    "queued write range with nonempty payload", "V",
);
pub(super) static COPY_LENGTH: Site = site(
    "issue/sched.rs::copy", "cp.copy.length",
    "copy extent", "E",
);
pub(super) static COPY_SOURCE_ALIGNMENT: Site = site(
    "issue/sched.rs::copy", "cp.copy.source_alignment",
    "nonzero extent and source device offset", "V",
);
pub(super) static COPY_DESTINATION_ALIGNMENT: Site = site(
    "issue/sched.rs::copy", "cp.copy.destination_alignment",
    "nonzero extent and destination device offset", "V",
);
pub(super) static COPY_LENGTH_ALIGNMENT: Site = site(
    "issue/sched.rs::copy", "cp.copy.length_alignment",
    "nonzero copy extent", "V",
);
pub(super) static COPY_OVERLAP: Site = site(
    "issue/sched.rs::copy", "cp.copy.overlap",
    "nonzero copy extent and known placements or feasible dword placement domain", "V",
);
pub(super) static FILL_ZERO: Site = site(
    "issue/sched.rs::fill32", "cp.fill.zero",
    "fill extent", "E",
);
pub(super) static FILL_ALIGNMENT: Site = site(
    "issue/sched.rs::fill32", "cp.fill.alignment",
    "nonempty fill and device placement", "V",
);
pub(super) static FILL_WORD: Site = site(
    "issue/sched.rs::fill32", "cp.fill.word",
    "CP fill value and extent", "E",
);
pub(super) static FENCE: Site = site(
    "issue/sched.rs::World::submit_wait", "cp.record.completion",
    "nonempty CP operation recorded", "G",
);
pub(super) static PICTURE_FENCE: Site = site(
    "prtpics/gpu.rs::Decoder::read_with_fence", "cp.record.picture_fence",
    "picture batch attempted native submit and wait", "G",
);

pub(super) static CP_HEAP: Site = site(
    "issue/sched.rs::cp_op", "cp.device.heap",
    "frame-space block allocation attempted", "E",
);

pub(super) static CP_DESTINATION: Site = site(
    "issue/sched.rs::fill32", "cp.fill.destination",
    "CP fill reaches Host::fill32", "P",
);
pub(super) static COPY_DESTINATION: Site = site(
    "issue/sched.rs::copy", "cp.copy.destination",
    "CP copy reaches Host::copy", "P",
);
pub(super) static COPY_SOURCE: Site = site(
    "issue/sched.rs::copy", "cp.copy.source",
    "CP copy reaches Host::copy", "P",
);
pub(super) static CPU_CURRENT: Site = site(
    "issue/sched.rs::check_read", "cp.cpu_read.current",
    "CP reads CPU source bytes", "P",
);
pub(super) static COPY_CPU_CURRENT: Site = site(
    "issue/sched.rs::copy", "cp.copy.cpu_stale",
    "copy reaches CPU mirror", "P",
);
pub(super) static CP_PLACEMENT: Site = site(
    "issue/sched.rs::cp_op", "cp.record.placement",
    "CP write/copy/fill reached", "P",
);
pub(super) static CP_NEW_RUN: Site = site(
    "issue/sched.rs::cp_op", "cp.record.new_run",
    "destination placed", "E",
);
pub(super) static CP_RECORD: Site = site(
    "issue/sched.rs::cp_op", "cp.record",
    "CP placement succeeded", "G",
);
pub(super) static CP_WRITTEN: Site = site(
    "issue/sched.rs::cp_op", "cp.record.written",
    "destination recording resolved", "E",
);
pub(crate) fn owns(row: RowKey<'_>) -> bool {
    row.family == "wifcomp" && (row.owner.starts_with("issue/sched.rs::")
        || row.owner.starts_with("fillproof.rs::") || row.owner.starts_with("prtpics/gpu.rs::"))
}

pub(super) fn device_offer() -> u64 {
    use std::hash::{Hash, Hasher};
    let ctx = crate::gpu::vk::ctx();
    let memory = &ctx.mem_props;
    let mut offer = std::collections::hash_map::DefaultHasher::new();
    ctx.queue_family.hash(&mut offer);
    for queue in &ctx.queue_family_properties {
        (queue.queue_flags.as_raw(), queue.queue_count).hash(&mut offer);
    }
    for heap in &memory.memory_heaps[..memory.memory_heap_count as usize] {
        (heap.size, heap.flags.as_raw()).hash(&mut offer);
    }
    for ty in &memory.memory_types[..memory.memory_type_count as usize] {
        (ty.heap_index, ty.property_flags.as_raw()).hash(&mut offer);
    }
    offer.finish()
}
