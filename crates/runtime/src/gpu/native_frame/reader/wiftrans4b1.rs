use super::*;
use crate::gpu::native_frame::{
    SparseHost,
    issue::allwhy::{
        CollectWithWhatIf, StrictCensus,
        what_if::{
            Scope, wiftrans,
            witness_audit::{collect, collect_reader_without_hook},
        },
    },
};
use std::cell::Cell;

thread_local! {
    static FAIL_RESERVATION: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn take_reservation_failure() -> bool {
    FAIL_RESERVATION.replace(false)
}

struct Capture;
impl CommandHook for Capture {
    fn command(&mut self, _: &CommandCtx<'_>) {}

    fn what_if_reader_predicate(&mut self, at: At, visit: ReaderPredicateVisit) {
        collect_reader_without_hook(at, visit);
    }

    fn what_if_reader(
        &mut self,
        at: At,
        check: TranslationCheck,
        outcome: WhatIfOutcome,
        operand: Option<u64>,
        why: &'static str,
    ) {
        let mut scope = Scope::default();
        wiftrans::record(&mut scope, at, check, 0, outcome, operand, why);
        collect(&scope);
    }
}

const COMMAND: u64 = 0x1000;
const DATA: u64 = 0x1800;

fn packet(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let header = 3 << 30 | (payload.len() as u32 - 1) << 16 | opcode << 8;
    std::iter::once(header)
        .chain(payload.iter().copied())
        .collect()
}

fn private(operation: u32, args: &[u32]) -> Vec<u32> {
    let payload: Vec<_> = [DS_MAGIC, operation]
        .into_iter()
        .chain(args.iter().copied())
        .collect();
    packet(op::NOP, &payload)
}

fn reader(words: &[u32], configured: bool, extra: &[u32]) -> Reader<CollectWithWhatIf> {
    let host = Arc::new(SparseHost::new());
    host.put(COMMAND, words);
    host.put(DATA, extra);
    host.set_limits(0x2000, 0x2000);
    let mut reader = Reader::with_diagnostics("reader-audit", 0, true, host, Default::default());
    if configured {
        reader.hook = Some(Box::new(Capture));
    }
    reader
}

fn walk(words: &[u32], configured: bool, extra: &[u32]) -> Reader<CollectWithWhatIf> {
    let mut reader = reader(words, configured, extra);
    reader.run(COMMAND, words.len() as u32);
    reader
}

pub(crate) fn audit_reader_fixtures() {
    opcode_matches_and_flow();
    policy_and_trace();
    argument_view_partition();
    reservation_failure_and_replay_live_boundaries();
}

pub(crate) fn sealed_packet_extent_fixtures() -> rdna::seal::WitnessBatch {
    use std::sync::Mutex;
    use rdna::seal::{Run, WitnessBatch};

    struct SealCapture(Arc<Mutex<WitnessBatch>>);
    impl CommandHook for SealCapture {
        fn command(&mut self, _: &CommandCtx<'_>) {}

        fn with_what_if_reader_batch(&mut self, evaluate: &mut dyn FnMut(&mut WitnessBatch, Run)) {
            evaluate(&mut self.0.lock().unwrap(), Run::Fixture);
        }
    }

    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let fitting = packet(op::NOP, &[0]);
    let truncated = packet(op::NOP, &[0, 0]);
    let undefined = [1 << 30];
    let filler = [2 << 30];
    let short_nop = [(3 << 30) | (0x3fff << 16) | (op::NOP << 8)];
    for words in [&fitting[..], &truncated[..1], &undefined, &filler, &short_nop] {
        let mut on = reader(words, false, &[]);
        on.hook = Some(Box::new(SealCapture(batch.clone())));
        on.run(COMMAND, words.len() as u32);
        let mut off = Reader::<StrictCensus>::with_diagnostics("extent-off", 0, true, on.host.clone(), Default::default());
        off.hook = Some(Box::new(SealCapture(batch.clone())));
        off.run(COMMAND, words.len() as u32);
        assert_eq!(off.stops, on.stops);
        assert_eq!(off.counts.packets, on.counts.packets);
    }
    Arc::try_unwrap(batch).ok().unwrap().into_inner().unwrap()
}

#[test]
fn recorded_packet_extent_seal() {
    let batch = sealed_packet_extent_fixtures();
    let branches: Vec<_> = batch.events().map(|(event, _, _)| (event.branch(), event.outcome())).collect();
    assert_eq!(branches, [
        ("translation.reader.extent.fits", rdna::seal::Outcome::Pass),
        ("translation.reader.extent.truncated", rdna::seal::Outcome::Fail),
        ("translation.reader.extent.undefined", rdna::seal::Outcome::Route("undefined")),
    ]);
    let catalogue = crate::seal_audit::catalogues::Catalogue::in_tree(crate::seal_audit::catalogues::runtime_path(), "wiftrans").unwrap();
    let rows = catalogue.catalogue_rows().unwrap();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter().filter(|entry| entry.row == extent::ROW).collect();
    let audit = crate::seal_audit::verify(rows.into_iter().filter(|row| row.key == extent::ROW), &entries,
        [&batch], crate::seal_audit::AuditMode::UNIT, &Default::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

#[test]
fn packet_extent_partition_covers_every_type_and_count() {
    for bytes in [0, 3, 4, 7, 8, 19, 65535, 65536, 65540] {
        let WhatIfOutcome::PacketExtentDomain { counted_passes, single_fits } =
            missing_header_extent_domain(bytes) else { panic!("missing extent partition") };
        for packet_type in 0..4 {
            for count in 0..0x4000 {
                let header = packet_type << 30 | count << 16;
                let expected = match packet_type {
                    1 => PacketExtent::Unknown,
                    2 => if single_fits { PacketExtent::Fits } else { PacketExtent::Truncated },
                    3 if count == 0x3fff => if single_fits { PacketExtent::Fits } else { PacketExtent::Truncated },
                    _ if count < u32::from(counted_passes) => PacketExtent::Fits,
                    _ => PacketExtent::Truncated,
                };
                assert_eq!(packet_extent(header_extent(header), bytes), expected);
            }
        }
    }
}

fn opcode_matches_and_flow() {
    // Every PAL type-3 opcode fits in eight bits. Run through the parser
    // with one legal payload size for each arm; zero reserved bits are
    // enough to enter every arm except the separate UCONFIG reserved arm.
    for opcode in 0..=255 {
        let minimum = pm4_min::PAYLOAD_MIN[opcode as usize];
        if draw_or_dispatch(opcode) {
            assert_eq!(minimum, 0);
        }
        let mut args = [0; 8];
        if opcode == op::REWIND {
            args[0] = 1 << 31;
        }
        walk(
            &packet(opcode, &args[..usize::from(minimum.max(1))]),
            true,
            &[],
        );
    }
    walk(&packet(op::SET_UCONFIG_REG_INDEX, &[1 << 16]), true, &[]);

    // The listed AGC operation values each select an arm; all other u32
    // values enter the same unmodelled arm. Use one member of that class.
    for operation in [
        pop::FLIP,
        pop::WAIT_SAFE_FOR_RENDERING,
        pop::WORKLOADS_ACTIVE,
        pop::WORKLOAD_COMPLETE,
        pop::LOD_STATS,
        pop::CONTEXT_STATE,
        pop::ACB_RESET,
        pop::PUSH_MARKER,
        pop::SET_MARKER,
        pop::POP_MARKER,
        pop::BRANCH,
        pop::DRAW_INDEX_MULTI_INSTANCED,
        u32::MAX,
    ] {
        let args = [0; 13];
        let count = pm4_min::private_args_min(operation).unwrap_or(4) as usize;
        walk(&private(operation, &args[..count]), true, &[]);
    }
    walk(
        &packet(op::INDIRECT_BUFFER, &[DATA as u32, 0, 1 << 20 | 1]),
        true,
        &[2 << 30],
    );
    walk(&packet(op::COND_EXEC, &[DATA as u32, 0, 0, 1]), true, &[0]);
    walk(&packet(op::REWIND, &[0]), true, &[]);
}

fn policy_and_trace() {
    walk(&[0, 0], true, &[]); // Type 0 carries one following dword.
    let overrun = packet(op::NOP, &[0, 0]);
    walk(&overrun[..1], true, &[]);

    let short = packet(op::COPY_DATA, &[0]);
    for configured in [false, true] {
        walk(&short, configured, &[]);
        walk(
            &private(pop::DRAW_INDEX_MULTI_INSTANCED, &[0; 7]),
            configured,
            &[],
        );
    }
    walk(
        &private(pop::DRAW_INDEX_MULTI_INSTANCED, &[0; 6]),
        true,
        &[],
    );

    let mut predicated = packet(op::SET_PREDICATION, &[1 << 16, DATA as u32, 0, 4]);
    let mut set = packet(op::SET_SH_REG, &[1, 778]);
    set[0] |= 1;
    predicated.extend(set);
    walk(&predicated, true, &[1]);

    let chain = packet(op::INDIRECT_BUFFER, &[DATA as u32, 0, 1 << 20 | 2]);
    let child = packet(op::NOP, &[0]);
    for active in [false, true] {
        let trace = Arc::new(TraceWriter::with_writer(Box::new(std::io::sink())).unwrap());
        trace.set_active(active);
        let mut shadow = reader(&chain, true, &child);
        shadow.trace = Some(trace.clone());
        shadow.run(COMMAND, chain.len() as u32);

        let mut strict = Reader::<StrictCensus>::with_diagnostics(
            "strict-control",
            0,
            true,
            shadow.host.clone(),
            Default::default(),
        );
        strict.trace = Some(trace);
        strict.run(COMMAND, chain.len() as u32);
        assert_eq!(strict.state(), shadow.state());
        assert_eq!(strict.stops, shadow.stops);
        assert_eq!(strict.counts.packets, shadow.counts.packets);
    }
}

fn argument_view_partition() {
    // Host::view returns a full view of exactly the requested dwords.
    // At the boundary, exercise the same native read helper both inside
    // that view and at the first index that must invoke its fallback.
    let words = [11_u32, 23];
    let view = super::super::effects::Words::new(words.as_ptr().cast(), words.len());
    let at = At {
        queue: 0,
        submit: 0,
        packet: COMMAND,
        seq: 0,
    };
    for (index, expected) in [(0, 11), (1, 23), (2, 37), (u64::MAX, 37)] {
        let value = Reader::<CollectWithWhatIf>::view_word(
            index,
            &view,
            || 37,
            |visit| {
                collect_reader_without_hook(at, visit.unwrap());
            },
        );
        assert_eq!(value, expected);
    }
}

pub(crate) fn live_only_reader_proofs() -> [crate::seal_audit::LiveOnlyProof<'static>; 6] {
    use crate::seal_audit::LiveOnlyProof;
    use rdna::seal::{RowKey, registry::SiteOwner};

    [
        LiveOnlyProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk",
                check: "site.13f3f62bcea3.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            boundary: SiteOwner { file: "crates/runtime/src/gpu/native_frame/reader.rs", function: "Reader<D>::walk" },
            reason: "submission spine is installed by the live executor; the saved queue attaches only its replay hook",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk",
                check: "site.ecd73d46cce7.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            boundary: SiteOwner { file: "crates/runtime/src/gpu/native_frame/reader.rs", function: "Reader<D>::walk" },
            reason: "submission spine is installed by the live executor; the saved queue attaches only its replay hook",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk",
                check: "site.8281ea86ed55.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            boundary: SiteOwner { file: "crates/runtime/src/gpu/native_frame/reader.rs", function: "Reader<D>::walk" },
            reason: "submission spine is installed by the live executor; the saved queue attaches only its replay hook",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private",
                check: "site.ca416b50f30f.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            boundary: SiteOwner { file: "crates/runtime/src/gpu/native_frame/reader.rs", function: "Reader<D>::private" },
            reason: "live LOD recorder owns the interval counters; the saved reader never installs that recorder",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private",
                check: "site.70ee72f235b5.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" },
            boundary: SiteOwner { file: "crates/runtime/src/gpu/native_frame/reader.rs", function: "Reader<D>::private" },
            reason: "live LOD recorder owns the interval counters; the saved reader never installs that recorder",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
        LiveOnlyProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::private",
                check: "site.c5ed6594f086.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            boundary: SiteOwner { file: "crates/runtime/src/gpu/native_frame/reader.rs", function: "Reader<D>::private" },
            reason: "live LOD recorder owns the interval counters; the saved reader never installs that recorder",
            reference: "reader::with_diagnostics and issue::sched::queue_thread; saved_queue_has_no_live_spine_or_lod_recorder",
        },
    ]
}

#[test]
fn saved_queue_has_no_live_spine_or_lod_recorder() {
    reservation_failure_and_replay_live_boundaries();
}

fn reservation_failure_and_replay_live_boundaries() {
    // The replay constructor used by sched::queue_thread supplies neither
    // a submission spine nor a LOD recorder. Test genuine packets that
    // would use those facilities if present.
    let load = packet(op::LOAD_SH_REG_INDEX, &[DATA as u32, 0, 1]);
    let mut reader = reader(&load, true, &[1, 55]);
    assert!(reader.spine.is_none() && reader.lod.is_none() && reader.live.is_none());
    FAIL_RESERVATION.set(true);
    reader.run(COMMAND, load.len() as u32);
    assert!(!reader.regs.proven(Space::Sh, 1));
    reader.run(COMMAND, load.len() as u32);
    assert_eq!(reader.reg(Space::Sh, 1), 55);
    assert!(reader.regs.proven(Space::Sh, 1));
    for args in [&[DATA as u32, 0, 4, 0][..], &[DATA as u32, 0, 4, 0, 0][..]] {
        walk(&private(pop::LOD_STATS, args), true, &[]);
    }
}
