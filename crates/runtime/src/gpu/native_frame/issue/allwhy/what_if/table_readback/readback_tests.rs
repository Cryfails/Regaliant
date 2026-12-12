//! Readback tests the range gate asked for. Every emitter kind has one
//! test that silences exactly that launch and expects the shared audit to
//! name it, and every readback-side loss (fenced copy, job output, record
//! identity) reaches the shared audit with the launch that lost it.

use super::*;
use crate::gpu::native_frame::{
    bindless,
    issue::{arena::Written, barrier::VkRecorder, seam::Recorder},
};
use std::collections::BTreeSet;
use std::sync::OnceLock;

type Rec = VkRecorder;

/// What the shared graphics capture left behind: the facts that a per
/// emitter test reads, taken once from the same run as the audit.
struct Snapshot {
    lookup_gaps: Vec<(u64, u64, Stage, &'static str)>,
    launch_gaps: Vec<(u64, u64, Emitter, &'static str, &'static str)>,
    missing: Vec<String>,
    witnessed: BTreeSet<(u64, u64)>,
}

static SNAPSHOT: OnceLock<Snapshot> = OnceLock::new();

pub(super) fn record_snapshot(scope: &Scope) {
    let probe = &scope.shader_probe;
    let audit = super::super::wifrange::audit_replay(1, &[], [&scope.sealed], probe.seal_gaps()).unwrap();
    let witnessed = scope.sealed.events().filter_map(|(_, _, input)| match input.provenance {
        Provenance::TableLookup { launch, .. } => Some((input.occurrence.command, launch)),
        _ => None,
    }).collect();
    let _ = SNAPSHOT.set(Snapshot {
        lookup_gaps: probe.lookup_gaps.iter().map(|gap| (gap.at.seq, gap.launch, gap.stage, gap.reason)).collect(),
        launch_gaps: probe.launch_gaps.iter().map(|gap| (gap.at.seq, gap.launch, gap.emitter, gap.kind, gap.reason)).collect(),
        missing: audit.missing().to_vec(),
        witnessed,
    });
}

fn snapshot() -> &'static Snapshot {
    // The snapshot comes from the capture the other tests share.
    let _ = super::tests::sealed_table_decisions();
    SNAPSHOT.get().expect("the graphics capture records its snapshot")
}

/// One silenced shader launch kind of the capture: the command, the
/// launches whose markers were suppressed, the launches that stayed loud
/// in the same command, the stages involved and the sites per stage.
struct Shader {
    seq: u64,
    silent: &'static [u64],
    loud: &'static [u64],
    stages: &'static [Stage],
    sites: usize,
}

fn suppressed_shader(kind: Shader, offered: fn() -> bool) {
    let snapshot = snapshot();
    // The device offer is read after the capture made the device.
    let offered = offered();
    let mut actual: Vec<_> = snapshot.lookup_gaps.iter().filter(|gap| gap.0 == kind.seq).copied().collect();
    let key = |&(seq, launch, stage, _): &(u64, u64, Stage, &str)| (seq, launch, stage.index());
    if !offered {
        // The made-up device does not offer this launch form, so the capture
        // records none of it: nothing is silenced and nothing is invented.
        eprintln!("command {} is not recorded on this device offer", kind.seq);
        assert!(actual.is_empty());
        assert!(snapshot.witnessed.iter().all(|&(seq, _)| seq != kind.seq));
        return;
    }
    let mut expected = Vec::new();
    for &launch in kind.silent {
        for &stage in kind.stages {
            expected.extend(std::iter::repeat_n((kind.seq, launch, stage, "lookup_marker_missing"), kind.sites));
        }
    }
    actual.sort_unstable_by_key(key);
    expected.sort_unstable_by_key(key);
    assert_eq!(actual, expected, "exactly the silenced launches are missing");
    // The shared audit names the silenced launch and no other.
    for &launch in kind.silent {
        for &stage in kind.stages {
            let launch_key = format!("lookup_marker_missing queue=0 submit=1 seq={} packet=0x0 launch={launch} stage={stage:?} ", kind.seq);
            let checks: &[&str] = if stage == Stage::Compute {
                &["table.select.index_rejected", "table.select.null_selected", "table.select.index_domain", "table.read.selected_slot"]
            } else {
                &["table.select.index_rejected", "table.select.null_selected"]
            };
            for check in checks {
                assert!(snapshot.missing.iter().any(|line| line.contains(check) && line.contains(&launch_key)),
                    "{check} lacks {launch_key}");
            }
        }
    }
    for &launch in kind.loud {
        let loud = format!("lookup_marker_missing queue=0 submit=1 seq={} packet=0x0 launch={launch} ", kind.seq);
        assert!(snapshot.missing.iter().all(|line| !line.contains(&loud)), "the loud launch {launch} was reported");
    }
    // Must change nothing: the markers a loud launch wrote still count and
    // a silenced launch has no witness.
    for &launch in kind.silent {
        assert!(!snapshot.witnessed.contains(&(kind.seq, launch)), "silenced launch {launch} has a witness");
    }
    for &launch in kind.loud {
        assert!(snapshot.witnessed.contains(&(kind.seq, launch)), "loud launch {launch} lost its witness");
    }
}

const BOTH: &[Stage] = &[Stage::Vertex, Stage::Fragment];
const COMPUTE: &[Stage] = &[Stage::Compute];

fn always() -> bool {
    true
}

fn recorded_records() -> bool {
    super::graphics_fixture::multi_record_offer()
}

fn counted() -> bool {
    super::graphics_fixture::multi_record_offer() && ctx().draw_indirect_count
}

#[test]
fn suppressed_markers_compute_direct() {
    suppressed_shader(Shader { seq: 20, silent: &[0], loud: &[], stages: COMPUTE, sites: 1 }, always);
}

#[test]
fn suppressed_markers_compute_base() {
    suppressed_shader(Shader { seq: 22, silent: &[0], loud: &[], stages: COMPUTE, sites: 1 }, always);
}

#[test]
fn suppressed_markers_compute_indirect() {
    suppressed_shader(Shader { seq: 23, silent: &[0], loud: &[], stages: COMPUTE, sites: 1 }, always);
}

#[test]
fn suppressed_markers_draw() {
    suppressed_shader(Shader { seq: 112, silent: &[1], loud: &[0], stages: BOTH, sites: 2 }, always);
}

#[test]
fn suppressed_markers_draw_first_instance() {
    suppressed_shader(Shader { seq: 117, silent: &[0], loud: &[], stages: BOTH, sites: 2 }, always);
}

#[test]
fn suppressed_markers_indexed() {
    suppressed_shader(Shader { seq: 113, silent: &[1], loud: &[0], stages: BOTH, sites: 2 }, always);
}

#[test]
fn suppressed_markers_indexed_first_instance() {
    suppressed_shader(Shader { seq: 116, silent: &[0], loud: &[], stages: BOTH, sites: 2 }, always);
}

#[test]
fn suppressed_markers_indirect() {
    suppressed_shader(Shader { seq: 118, silent: &[0, 1], loud: &[], stages: BOTH, sites: 2 }, recorded_records);
}

#[test]
fn suppressed_markers_indirect_count() {
    suppressed_shader(Shader { seq: 119, silent: &[0, 1], loud: &[], stages: BOTH, sites: 2 }, counted);
}

#[test]
fn suppressed_markers_indexed_indirect() {
    suppressed_shader(Shader { seq: 120, silent: &[0, 1], loud: &[], stages: BOTH, sites: 2 }, recorded_records);
}

#[test]
fn suppressed_markers_indexed_indirect_count() {
    suppressed_shader(Shader { seq: 121, silent: &[0, 1], loud: &[], stages: BOTH, sites: 2 }, counted);
}

/// A resolver emitter silences its second launch (the first completes).
fn suppressed_resolver(seq: u64, emitter: Emitter, picture: bool) {
    assert!(super::tests::RESOLVER_EMITTERS.contains(&(seq, emitter, picture)));
    let snapshot = snapshot();
    let gaps: Vec<_> = snapshot.launch_gaps.iter().filter(|gap| gap.0 == seq).collect();
    assert_eq!(gaps, [&(seq, 1, emitter, "lookup_marker_missing", "table_probe_resolver_completion_missing")],
        "only the silenced launch is missing, the completed launch 0 is not");
    let key = format!("queue=0 submit=1 seq={seq} packet=0x0 launch=1 emitter={emitter:?}");
    assert!(snapshot.missing.iter().any(|line| line.contains("descriptor.tsharp.spec")
        && line.contains("lookup_marker_missing reason=table_probe_resolver_completion_missing ") && line.contains(&key)), "{key}");
    let loud = format!("queue=0 submit=1 seq={seq} packet=0x0 launch=0 emitter={emitter:?}");
    assert!(snapshot.missing.iter().all(|line| !line.contains(&loud)));
}

#[test]
fn suppressed_markers_compute_resolver_plain() {
    suppressed_resolver(24, Emitter::ComputeResolver, false);
}

#[test]
fn suppressed_markers_compute_resolver_picture() {
    suppressed_resolver(26, Emitter::ComputeResolver, true);
}

#[test]
fn suppressed_markers_draw_resolver_plain() {
    suppressed_resolver(27, Emitter::DrawResolver, false);
}

#[test]
fn suppressed_markers_draw_resolver_picture() {
    suppressed_resolver(25, Emitter::DrawResolver, true);
}

// Readback-side losses, on the real device buffers and the real fenced copy.

fn with_device(test: impl FnOnce(&mut Rec)) {
    let _device = crate::mem::test_state::DEVICE.lock();
    let _stream = bindless::one_stream();
    crate::gpu::vk::init().expect("device for the readback fixtures");
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    test(&mut rec);
}

fn at(seq: u64) -> At {
    At { queue: 0, submit: 1, seq, packet: 0 }
}

fn request(job: Option<usize>) -> Request {
    Request { table: 3, entry: 2, block_word: 0, resolver_job: job, known_base: None }
}

const NO_SHADER: Result<(&[TableLookupSite], TableProbeSeal), &str> = Err("table_probe_no_shader_lookup");

fn publication() -> TexturePublication {
    TexturePublication { seal: TableProbeSeal::default(), version: 1, views: HashMap::new() }
}

/// Overwrite words of the device record, as a shader would have, before the
/// fenced copy.
fn device_write(probe: &Probe, cb: vk::CommandBuffer, slab: usize, byte: u64, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let stage = vk::PipelineStageFlags2::ALL_TRANSFER;
    let write = vk::AccessFlags2::TRANSFER_WRITE;
    let order = vk::MemoryBarrier2::default().src_stage_mask(stage).src_access_mask(write).dst_stage_mask(stage).dst_access_mask(write);
    unsafe {
        let device = &ctx().device;
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[order]));
        device.cmd_update_buffer(cb, probe.buffers[slab].device.0, byte, &bytes);
    }
}

fn fence(probe: &mut Probe, rec: &mut Rec, scope: &mut Scope, copy: bool) {
    if copy {
        probe.record_copies(|| rec.cmd());
    }
    rec.submit_wait().unwrap();
    probe.after_fence(scope);
}

fn key(seq: u64, launch: u64, emitter: Emitter) -> String {
    format!("queue=0 submit=1 seq={seq} packet=0x0 launch={launch} emitter={emitter:?}")
}

fn assert_in_audit(probe: &Probe, scope: &Scope, rows: &[(u64, u64, Emitter, &str)]) {
    let audit = super::super::wifrange::audit_replay(1, &[], [&scope.sealed], probe.seal_gaps()).unwrap();
    for &(seq, launch, emitter, reason) in rows {
        let key = key(seq, launch, emitter);
        assert!(audit.missing().iter().any(|line| line.contains(&format!("lookup_probe_unavailable reason={reason} "))
            && line.contains(&key)), "{reason} {key}");
    }
}

fn launch_rows(probe: &Probe) -> Vec<(u64, u64, Emitter, &'static str)> {
    probe.launch_gaps.iter().map(|gap| (gap.at.seq, gap.launch, gap.emitter, gap.reason)).collect()
}

#[test]
fn a_missing_fenced_copy_reaches_the_audit_for_every_readback_kind() {
    with_device(|rec| {
        let c = ctx();
        let (args, memory) = c.device_buffer(64, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        let mut rows = Vec::new();
        for copy in [false, true] {
            let mut scope = Scope::default();
            let mut probe = Probe::default();
            let cb = rec.cmd();
            unsafe { c.device.cmd_fill_buffer(cb, args, 0, 64, 0) };
            let site = [TableLookupSite { image_pc: 0, load_pc: 0, resource: 3 }];
            let lookup = [Lookup { table: 3, entries: 1 }];
            let dispatch = Arguments::Dispatch([1; 3]);
            let seal = TableProbeSeal::default();
            // A sampled request without shader lookups.
            let ticket = probe.begin(at(40), cb, vec![request(None)], &[0], 0, &[], Vec::new(), None, dispatch, NO_SHADER).unwrap();
            probe.queue_compute(ticket, 3);
            // A full-table device request without shader lookups.
            let device = vec![DeviceRequest { resource: 3, table_entry: None, job: 0 }];
            let ticket = probe.begin(at(41), cb, Vec::new(), &[0], 0, &[], device, None, dispatch, NO_SHADER).unwrap();
            probe.queue_compute(ticket, 4);
            // A compute shader lookup.
            let ticket = probe.begin(at(42), cb, Vec::new(), &[0], 0, &lookup, Vec::new(), None, dispatch, Ok((&site, seal))).unwrap();
            probe.queue_compute(ticket, 5);
            // A graphics lookup of one draw.
            let draw = Arguments::Draw { vertices: 1, instances: 1 };
            let ticket = probe.begin_graphics(at(43), 6, cb, Stage::Vertex, 1, 0, &lookup, draw, &site, seal).unwrap();
            probe.queue(ticket);
            // A graphics lookup of two indirect records.
            let indirect = Arguments::DrawIndirect { buffer: args, offset: 0, max_draws: 2, stride: 16, count_offset: None };
            let ticket = probe.begin_graphics(at(44), 7, cb, Stage::Fragment, 1, 0, &lookup, indirect, &site, seal).unwrap();
            probe.queue(ticket);
            fence(&mut probe, rec, &mut scope, copy);
            let lost: Vec<_> = launch_rows(&probe).into_iter().filter(|row| row.3 == "table_probe_fenced_copy_missing").collect();
            if copy {
                // Must change nothing: with the copy recorded no launch is lost.
                assert!(lost.is_empty(), "{lost:?}");
                continue;
            }
            rows = vec![
                (40, 3, Emitter::Shader(Stage::Compute), "table_probe_fenced_copy_missing"),
                (41, 4, Emitter::Shader(Stage::Compute), "table_probe_fenced_copy_missing"),
                (42, 5, Emitter::Shader(Stage::Compute), "table_probe_fenced_copy_missing"),
                (43, 6, Emitter::Shader(Stage::Vertex), "table_probe_fenced_copy_missing"),
                (44, 7, Emitter::Shader(Stage::Fragment), "table_probe_fenced_copy_missing"),
                (44, 8, Emitter::Shader(Stage::Fragment), "table_probe_fenced_copy_missing"),
            ];
            assert_eq!(lost, rows);
            assert!(probe.launch_gaps.iter().filter(|gap| gap.at.seq == 44).all(|gap| gap.argument_gap == Some("table_probe_indirect_arguments_unobserved")));
            assert!(probe.launch_gaps.iter().filter(|gap| gap.at.seq != 44).all(|gap| gap.argument_gap.is_none()));
            assert_in_audit(&probe, &scope, &rows);
        }
        assert_eq!(rows.len(), 6);
        unsafe {
            c.device.destroy_buffer(args, None);
            c.device.free_memory(memory, None);
        }
    });
}

#[test]
fn a_missing_job_output_reaches_the_audit_with_the_resolver_launch() {
    with_device(|rec| {
        let done = rdna::kernels::RESOLVE_PROBE_JOB_COMPLETION_BYTE;
        for completed in [false, true] {
            let mut scope = Scope::default();
            let mut probe = Probe::default();
            let cb = rec.cmd();
            let device = vec![DeviceRequest { resource: 3, table_entry: None, job: 1 }];
            let mut ticket = probe.begin(at(50), cb, vec![request(Some(0))], &[0], 0, &[], device, None, Arguments::Dispatch([1; 3]), NO_SHADER).unwrap();
            let outputs = ticket.resolver_outputs();
            assert_eq!(outputs.len(), 2);
            // The sampled request and the full-table request come from two resolver launches.
            ticket.resolver_recorded(9, &outputs[..1], publication());
            ticket.resolver_recorded(10, &outputs[1..], publication());
            let (slab, base, device_offset) = {
                let region = &probe.readbacks[ticket.readback];
                (region.slab, region.offset, ticket.device_offset)
            };
            if completed {
                // The resolver's first dispatch invocation writes the job's completion word.
                for start in [HEADER_BYTES, device_offset] {
                    device_write(&probe, cb, slab, base + start + done, &[rdna::kernels::RESOLVE_PROBE_COMPLETED]);
                }
            }
            probe.queue_compute(ticket, 2);
            fence(&mut probe, rec, &mut scope, true);
            let rows = launch_rows(&probe);
            if completed {
                // Must change nothing: finished jobs lose no launch.
                assert!(rows.is_empty(), "{rows:?}");
            } else {
                assert_eq!(rows, [
                    (50, 9, Emitter::ComputeResolver, "table_probe_resolver_output_missing"),
                    (50, 10, Emitter::ComputeResolver, "table_probe_resolver_output_missing"),
                ]);
                assert_in_audit(&probe, &scope, &rows);
            }
        }
    });
}

#[test]
fn a_record_identity_mismatch_reaches_the_audit_with_its_launch() {
    with_device(|rec| {
        let done = rdna::kernels::RESOLVE_PROBE_JOB_COMPLETION_BYTE;
        // (table written, entry written, resolver launch of the request)
        for (table, entry, resolver) in [(3, 2, None), (4, 2, None), (3, 5, None), (4, 5, Some(11)), (3, 2, Some(11)), (3, 6, Some(11))] {
            let mut scope = Scope::default();
            let mut probe = Probe::default();
            let cb = rec.cmd();
            let mut ticket = probe.begin(at(60), cb, vec![request(resolver.map(|_| 0))], &[0], 0, &[], Vec::new(), None, Arguments::Dispatch([1; 3]), NO_SHADER).unwrap();
            let outputs = ticket.resolver_outputs();
            if let Some(launch) = resolver {
                ticket.resolver_recorded(launch, &outputs, publication());
            }
            let (slab, base) = {
                let region = &probe.readbacks[ticket.readback];
                (region.slab, region.offset + HEADER_BYTES)
            };
            // The shader or resolver stores the table and entry it actually served.
            device_write(&probe, cb, slab, base, &[table, entry]);
            if resolver.is_some() {
                device_write(&probe, cb, slab, base + done, &[rdna::kernels::RESOLVE_PROBE_COMPLETED]);
            }
            probe.queue_compute(ticket, 4);
            fence(&mut probe, rec, &mut scope, true);
            let rows = launch_rows(&probe);
            if (table, entry) == (3, 2) {
                // Must change nothing: the record that names its own request loses no launch.
                assert!(rows.is_empty(), "{rows:?}");
            } else {
                let (launch, emitter) = resolver.map_or((4, Emitter::Shader(Stage::Compute)), |launch| (launch, Emitter::ComputeResolver));
                assert_eq!(rows, [(60, launch, emitter, "table_probe_record_identity_mismatch")]);
                assert_in_audit(&probe, &scope, &rows);
            }
        }
    });
}
