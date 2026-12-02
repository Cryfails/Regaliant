use super::super::{Row, Tag, U, code};
use super::{reconcile, repeat, wire};
use code::disposition as d;

#[derive(Default)]
struct Fixture(Vec<Row>);

impl Fixture {
    fn row(&mut self, tick: u64, tag: Tag, parent: u64, w: [u64; 8]) -> u64 {
        let id = (1 << 56) | (1 << 32) | (self.0.len() as u64 + 1);
        self.0.push(Row { tick, id, parent, w, epoch: 1, tag: tag as u16, writer: 0 });
        id
    }

    fn words(&mut self, tick: u64, parent: u64, kind: u64, data: &[u64]) -> u64 {
        let mut w = [U; 8];
        w[..3].copy_from_slice(&[kind, 0, data.len() as u64]);
        w[3..3 + data.len()].copy_from_slice(data);
        self.row(tick, Tag::Words, parent, w)
    }

    fn draw_owner(&mut self, stale: bool, copy: bool) {
        let range = [2000, 2004];
        self.row(110, Tag::Buffer, 0, [4000, range[0], range[1], range[0], 11, 1, 17, U]);
        let owner = self.row(111, Tag::Upper, 0, [0xaa, 17, 9, 3000, 3008, 0xbb, 0, U]);
        self.row(112, Tag::Identity, owner, [U, 3, 4, 5, 6, 7, 8, U]);
        self.row(113, Tag::Fiber, owner, [17, 1, 3000, 3100, 5, 0, U, U]);
        if stale {
            self.row(114, Tag::Fiber, 0, [17, 1, 3000, 3100, 2, 0, U, U]);
            self.row(115, Tag::Fiber, 0, [17, 2, 3000, 3100, 1, 0, U, U]);
            self.row(116, Tag::Buffer, 0, [4000, range[0], range[1], range[0], 12, 1, 17, U]);
        }
        let span = self.row(117, Tag::Span, owner, [4000, 11, range[0], range[1], 0xbb, 0, 9, 3]);
        self.row(118, Tag::Fiber, span, [17, 1, 3000, 3100, 5, 0, U, U]);
        if copy {
            self.row(119, Tag::Copy, 0, [range[0], 11, 5000, 12, 4, 1, U, U]);
        }
    }

    fn packet(&mut self, tick: u64, q: u64, submit: u64, base: u64, kind: u64) -> u64 {
        let api = if q == 0 { 2 } else { 4 };
        self.row(tick, Tag::Submit, 0, [q, submit, 3, 0, base, 1, api, d::ACCEPTED]);
        let root = self.row(tick + 1, Tag::Root, 0, [q, submit, 0, base, 4, submit, U, 0]);
        self.row(tick + 2, Tag::Packet, root, [base, 0, 1, 0xc0002700, U, 1, kind, 1])
    }

    fn outcome(&mut self, tick: u64, packet: u64, kind: u64, ordinal: u64, count: u64, attempt: u64) -> u64 {
        self.row(tick, Tag::Outcome, packet, [kind, d::KEPT, ordinal, U, U, count, 0, attempt])
    }

    fn settle(&mut self, first: u64, q: u64, attempt: u64, members: u64) {
        self.row(920, Tag::Batch, first, [attempt, attempt, q, d::SUBMITTED, U, first, members, U]);
    }

    fn signature(&mut self, tick: u64, id: u64, part: u64, value: u64) {
        let (component, definition, slots) = if part == 0 {
            let pipe = self.words(tick, id, code::words::PIPELINE_KEY, &[value]);
            (code::signature::PROGRAM, self.words(tick, id, code::words::PROGRAM, &[0, pipe]), U)
        } else {
            (code::signature::BOUND, self.words(tick, id, code::words::BOUND_SET, &[0]), 0)
        };
        self.row(tick + 1, Tag::Signature, id, [component, definition, 0xdead, 0xbeef, 1, slots, 0, U]);
    }
}

#[test]
fn preserves_multi_members_and_late_batch_disposition() {
    let mut f = Fixture::default();
    f.draw_owner(false, false);
    let packet = f.packet(120, 0, 30, 2000, 0);
    let first = f.outcome(130, packet, 0, 0, 3, 1);
    f.outcome(131, packet, 0, 1, 3, 1);
    f.outcome(132, packet, 0, 2, 3, 1);
    f.settle(first, 0, 1, 3);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert!(lower.faults.is_empty());
    assert_eq!(lower.commands.iter().filter(|c| c.executed).map(|c| c.ordinal).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(lower.commands.iter().all(|c| matches!(c.join, reconcile::Join::Incomplete(_))));
}

#[test]
fn translates_a_copy_to_its_source_span() {
    let mut f = Fixture::default();
    f.draw_owner(false, true);
    let packet = f.packet(120, 0, 30, 5000, 0);
    let id = f.outcome(130, packet, 0, 0, 1, 1);
    f.settle(id, 0, 1, 1);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert!(lower.commands[0].copied);
    assert_eq!(lower.commands[0].candidates, 1);
    assert!(matches!(lower.commands[0].join, reconcile::Join::Incomplete(_)));
}

#[test]
fn reused_fiber_stack_and_cb_do_not_own_a_new_packet() {
    let mut f = Fixture::default();
    f.draw_owner(true, false);
    let packet = f.packet(120, 0, 30, 2000, 0);
    let id = f.outcome(130, packet, 0, 0, 1, 1);
    f.settle(id, 0, 1, 1);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert_eq!(lower.commands[0].join, reconcile::Join::Unowned);
    assert_eq!(lower.commands[0].candidates, 0);
}

#[test]
fn acb_dispatch_has_lower_role_without_an_owner() {
    let mut f = Fixture::default();
    let packet = f.packet(120, 5, 30, 2000, 1);
    let id = f.outcome(130, packet, 1, 0, 1, 1);
    f.row(131, Tag::Stage, id, [2, 0x1008998c00, U, 0xb6fd993a465b22d9, U, U, 0, 0]);
    f.settle(id, 5, 1, 1);
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    let cmd = &lower.commands[0];
    assert!(cmd.executed);
    assert_eq!(cmd.origin.q, 5);
    assert_eq!(cmd.family, "triangle_index_cull_variant_unknown");
    assert_eq!(cmd.join, reconcile::Join::Unowned);
    assert_eq!(cmd.candidates, 0);
}

fn adjacent(changed: bool, skip: bool) -> repeat::Repeat {
    let mut f = Fixture::default();
    for (tick, submit, base, value) in [(120, 30, 2000, 7), (if skip { 320 } else { 220 }, 31, 8000, if changed { 8 } else { 7 })]
    {
        let packet = f.packet(tick, 5, submit, base, 1);
        let id = f.outcome(tick + 3, packet, 1, 0, 1, submit);
        f.signature(tick + 4, id, 0, value);
        f.signature(tick + 6, id, 1, 9);
        f.settle(id, 5, submit, 1);
    }
    let cap = wire::fixture(f.0);
    let lower = reconcile::lower(&cap);
    assert!(lower.faults.is_empty());
    repeat::collect(&cap, &lower)
}

#[test]
fn compares_lower_roles_across_adjacent_rotating_buffers_only() {
    let repeats = adjacent(false, false);
    let key = |flip, part| (flip, 5, "unknown".into(), 1, U, part);
    assert_eq!(repeats.counts[&key(1, 2)].no_previous, 1);
    assert_eq!(repeats.counts[&key(2, 2)].same, 1);
    let skipped = adjacent(false, true);
    assert_eq!(skipped.counts[&key(3, 2)].no_previous, 1);
}

#[test]
fn equal_digests_do_not_make_different_definitions_equal() {
    let repeats = adjacent(true, false);
    let key = |part| (2, 5, "unknown".into(), 1, U, part);
    assert_eq!(repeats.digest_collisions, 1);
    assert_eq!(repeats.counts[&key(0)].changed, 1);
    assert_eq!(repeats.counts[&key(1)].same, 1);
    assert_eq!(repeats.counts[&key(2)].changed, 1);
}

fn measured_window() -> wire::Capture {
    let mut cap = wire::fixture(Vec::new());
    cap.meta.version = 2;
    cap.meta.frequency = 1_000_000;
    cap.meta.reset_sequence = 90;
    for i in 0..10u64 {
        let sequence = 91 + i;
        let tick = 100_000 + i * 10_000;
        let counts = [17 * i, 13 * i, 7 * i, 3 * i];
        let index = cap.reference.len() as u64;
        let sample = |begin, seq, end| [begin, seq, counts[0], counts[1], counts[2], counts[3], seq, end];
        cap.reference.push(sample(tick - 3, sequence - 1, tick - 2));
        cap.reference.push(sample(tick + 2, sequence, tick + 3));
        cap.meta.boundaries.push(wire::Boundary {
            role: i, sequence, queue: u64::from(crate::gpu::GFX), submission: 17 + i, tick,
            ticket: if i < 4 { 4000 + i } else { U }, ordinal: 5100 + i, generation: 8,
            presented: tick + 3000, shown: tick + 3300, samples: [index, index + 1], width: 6, miss: 0,
        });
    }
    cap
}

#[test]
fn missing_middle_bracket_does_not_select_a_later_run() {
    let mut cap = measured_window();
    assert!(super::measure::reference(&cap).iter().all(|r| r.counts == [17, 13, 7, 3]));
    cap.meta.boundaries[4].miss = 2;
    cap.meta.boundaries[4].samples = [U; 2];
    for i in 0..9u64 {
        let seq = 101 + i;
        let tick = 200_000 + i * 10_000;
        let n = 200 + i;
        cap.reference.push([tick - 2, seq - 1, n, n, n, n, seq - 1, tick - 1]);
        cap.reference.push([tick + 1, seq, n, n, n, n, seq, tick + 2]);
    }
    let refs = super::measure::reference(&cap);
    assert_eq!(refs.len(), 8);
    assert_eq!(refs.iter().filter(|r| r.status == "missing").map(|r| r.flip).collect::<Vec<_>>(), [95, 96]);
    assert_eq!(refs[7].flip, 99);
    assert_eq!(cap.meta.boundaries[9].sequence, 100);
}

fn measured_csv(cap: &wire::Capture) -> String {
    use std::fmt::Write;
    let mut s = String::from("flip,interval_ms,gpu_busy,cp_frame,cp_w_workers,cp_w_slot,cp_w_foreign,cp_cpu");
    for which in ["prev", "end"] {
        for field in ["ordinal", "generation", "submission", "cp_tick", "present_tick", "shown_tick"] {
            write!(s, ",native_{which}_{field}").unwrap();
        }
    }
    s.push('\n');
    for pair in cap.meta.boundaries[..9].windows(2) {
        write!(s, "{},10.000,4.000,10.000,2.000,1.000,1.000,6.000", pair[1].ordinal).unwrap();
        for b in pair {
            for n in b.edge().unwrap() {
                write!(s, ",{n}").unwrap();
            }
        }
        s.push('\n');
    }
    s
}

#[test]
fn matches_eight_display_keys_with_leading_edge_and_separate_guard() {
    let mut cap = measured_window();
    let csv = measured_csv(&cap);
    let cost = super::measure::Frames::from_csv(&csv, &cap).ok().unwrap();
    assert_eq!((cost.n, cost.mean, cost.cp_cpu), (8, 10.0, 6.0));
    assert_ne!(cap.meta.boundaries[0].ordinal, cap.meta.boundaries[0].sequence);
    assert_ne!(cap.meta.boundaries[0].ordinal, cap.meta.boundaries[0].ticket);
    assert_eq!(cap.meta.boundaries[9].ordinal, 5109);
    assert!(!csv.contains("\n5100,") && !csv.contains("\n5109,"));

    let duplicate = format!("{csv}{}\n", csv.lines().nth(1).unwrap());
    assert_eq!(super::measure::Frames::from_csv(&duplicate, &cap).err(), Some("duplicate_or_unordered_profile_row"));
    let swapped = csv.replacen(",5100,8,17,", ",5100,8,99,", 1);
    assert_eq!(super::measure::Frames::from_csv(&swapped, &cap).err(), Some("conflicting_profile_edge"));
    cap.meta.boundaries[4].ordinal += 1;
    assert_eq!(super::measure::Frames::from_csv(&csv, &cap).err(), Some("intervening_or_stale_presentation"));
    cap.meta.boundaries[4].ordinal -= 1;
    cap.meta.boundaries[0].shown = U;
    assert_eq!(super::measure::Frames::from_csv(&csv, &cap).err(), Some("missing_accepted_to_shown_edge"));
    assert!(super::measure::reference(&cap).iter().all(|r| r.status == "bracketed"));
}

#[test]
fn same_local_acb_index_has_distinct_cohort_and_late_settlement() {
    let mut f = Fixture::default();
    for (queue, base, enqueued, execution_tick, attempt) in [(0x50, 2000, 0, 925, 8), (0x51, 4000, 1, 225, 9)] {
        let submit = f.row(120, Tag::Submit, 0, [queue, 17, 0, 0, base, 1, code::submit::ACB, d::ACCEPTED]);
        f.words(120, submit, code::words::SUBMIT_SEQUENCE, &[enqueued]);
        let root = f.row(execution_tick - 1, Tag::Root, 0, [queue, 17, 0, base, 4, attempt, U, 0]);
        f.words(execution_tick - 1, root, code::words::ORIGIN, &[base, base, enqueued]);
        let packet = f.row(execution_tick, Tag::Packet, root, [base, 0, 1, 0xc0002700, U, U, 1, 1]);
        let member = f.outcome(execution_tick + 1, packet, 1, 0, 1, attempt);
        f.row(950, Tag::Batch, member, [attempt, 81 + attempt, queue, d::COMPLETE, 1, member, 1, U]);
    }
    let mut cap = wire::fixture(f.0);
    cap.meta.version = 2;
    cap.meta.numbers = [0, 8, 9];
    let lower = reconcile::lower(&cap);
    assert!(lower.faults.is_empty(), "{:?}", lower.faults);
    let a = &lower.commands[0];
    let b = &lower.commands[1];
    assert_eq!((a.origin.q, a.origin.submit, a.cohort, a.execution_flip), (0x50, 17, Some(1), None));
    assert_eq!((b.origin.q, b.origin.submit, b.cohort, b.execution_flip), (0x51, 17, Some(2), Some(2)));
    assert!(a.executed && b.executed);
}

#[test]
fn unfocused_stretches_match_but_mixed_or_unsampled_do_not() {
    use std::fmt::Write;
    let mut focus = "stretch,yes,no\n".to_owned();
    for stretch in wire::WINDOWS {
        writeln!(focus, "v06|{stretch}|1,0,3").unwrap();
    }
    let decide = |text: &str| super::measure::read_focus(text, "v06", super::Series::Normal, &[1; 5]);
    assert_eq!(decide(&focus), Some(false));
    assert_eq!(decide(&focus.replace("v06|O|1,0,3", "v06|O|1,1,3")), None);
    assert_eq!(decide(&focus.replace("v06|A3|1,0,3", "v06|A3|1,0,0")), None);
}

#[test]
fn a3_does_not_expand_counts_and_a3_drift_only_blocks_s_price() {
    let cost = |sum_us: u128| super::measure::Cost {
        n: 8, mean: sum_us as f64 / 8_000.0, interval_sum_ticks: Some(sum_us), frequency: 1_000_000, ..Default::default()
    };
    let [a, o, a2, s, a3] = [160_000, 164_000, 160_000, 165_000, 180_000].map(cost);
    let (_, _, o_delta, o_status) = super::bracket_price(&a, &o, &a2, 1_840_750, true);
    let (_, _, s_delta, s_status) = super::bracket_price(&a2, &s, &a3, 1_840_750, true);
    assert_eq!((o_delta, o_status), (0.5, "matched"));
    assert!(s_delta.is_nan());
    assert_eq!(s_status, "off_drift");
    let exact_ceiling = cost(160_000 + 14_726);
    assert_eq!(super::bracket_price(&a, &o, &exact_ceiling, 1_840_750, true).3, "matched");

    let controls = [[20; 8], [22; 8]];
    let a3_counts = [250; 8];
    let s_counts = [23; 8];
    assert!(!super::envelope(&controls[0], &controls[1], &s_counts).1);
    assert!(super::envelope(&controls[0], &a3_counts, &s_counts).1);
}

fn metadata_bytes(legacy: bool) -> Vec<u8> {
    use super::super::{incomplete, write_bytes, write_words};
    let flags = if legacy { incomplete::SHARED_FRAMES } else { 0 };
    let mut data = Vec::new();
    write_words(&mut data, &[
        1_000_000, 1, 2, 1, 1, 0, 8, 8, 10, 130, 150, 11, 19, 20, 20, 100, 110, flags,
        0, 0, 0, 0, 500, 2000, 1, 0, 0,
    ]).unwrap();
    for value in [b"A".as_slice(), b"", b""] {
        write_bytes(&mut data, value).unwrap();
    }
    write_words(&mut data, &[0; 12]).unwrap();
    write_words(&mut data, &[0, 128]).unwrap();
    for i in 0..128 {
        write_words(&mut data, &[i, 0, 0, 0, 0]).unwrap();
    }
    write_words(&mut data, &[2, 1, 2, 1, 1, 3, 4, 0, 0, 0]).unwrap();
    write_words(&mut data, &[0; 38]).unwrap();
    if !legacy {
        write_words(&mut data, &[0, 0, 10]).unwrap();
        for _ in 0..10 {
            write_words(&mut data, &[U; 14]).unwrap();
        }
        write_words(&mut data, &[0; 16]).unwrap();
    }
    data
}

#[test]
fn reads_legacy_framing_and_rejects_an_empty_r1b_revision() {
    use super::super::{FILE_END, FILE_MAGIC, FOOTER_BYTES, PREFIX_BYTES, ROW_BYTES, incomplete, read_header, write_words};
    let meta = metadata_bytes(true);
    let length = PREFIX_BYTES + FOOTER_BYTES + meta.len() as u64;
    let mut bytes = FILE_MAGIC.to_vec();
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&(ROW_BYTES as u32).to_le_bytes());
    write_words(&mut bytes, &[meta.len() as u64, 0, 0, 0]).unwrap();
    bytes.extend_from_slice(&meta);
    bytes.extend_from_slice(&FILE_END);
    write_words(&mut bytes, &[length]).unwrap();
    let header = read_header(&mut std::io::Cursor::new(bytes)).unwrap();
    let mut faults = std::collections::BTreeSet::new();
    let legacy = wire::Metadata::parse(header.version, meta, &mut faults).unwrap();
    assert_eq!(legacy.version, 1);
    assert_ne!(legacy.flags & incomplete::SHARED_FRAMES, 0);
    assert!(legacy.boundaries.is_empty() && faults.contains("revision") && faults.contains("legacy_diagnostic_only"));
    faults.clear();
    let r1b = wire::Metadata::parse(2, metadata_bytes(false), &mut faults).unwrap();
    assert_eq!(r1b.version, 2);
    assert_eq!(r1b.boundaries.len(), 10);
    assert_eq!(r1b.revision_kind, 0);
    assert!(faults.contains("revision"));
}

// The later merged run checks both real views, then the zero boot with the
// independent recorder on. Match all five arm acks and final files, including
// A3's final path before the host's note ak done and a duplicate EndLines.
// Use the renamed frozen executable to confirm all dumps retain its full
// build checkout revision and log line 2 RSDS. Keep the exact CSVs and checks.

#[test]
fn published_counter_identity_uses_both_local_residuals() {
    let mut m = wire::Metadata::default();
    m.queues.insert(5, 31);
    for (i, audit) in m.audit.iter_mut().enumerate() {
        audit.present = true;
        audit.precise = true;
        let (site, local) = if i < 2 { (3, 4) } else { (10, 1) };
        audit.writers.push([0, 5, 2, site, local, 0, 0, 0]);
        audit.logical.push([0, site, site, 0, 0, 0]);
    }
    m.status[0][..3].copy_from_slice(&[1, 100, 200]);
    m.status[1][..3].copy_from_slice(&[1, 110, 210]);
    let mut report = String::new();
    assert!(super::reconcile_executor(&mut report, "4-2", "O", &m));
    m.audit[2].logical[0][1] -= 1;
    assert!(!super::reconcile_executor(&mut report, "4-2", "O", &m));
    assert!(report.contains("logical_residual=1"));
    m.audit[2].logical[0][1] += 1;
    m.status[1][1] += 1;
    assert!(!super::reconcile_executor(&mut report, "4-2", "O", &m));
    assert!(report.contains("kind=draw,status_delta=11,accounted_delta=10,residual=1,status=insufficient"));
}

#[test]
fn display_gate_compares_integer_sums_at_the_boundary() {
    let cost = |ticks| super::measure::Cost {
        n: 8, interval_sum_ticks: Some(ticks), frequency: 10_000_000, ..Default::default()
    };
    let off = [cost(900_000), cost(800_000), cost(700_000)];
    assert_eq!(super::frame_ceiling(&cost(1_600_000), off.each_ref()).0, "pass");
    assert_eq!(super::frame_ceiling(&cost(1_600_001), off.each_ref()).0, "fail");
    assert_eq!(super::frame_ceiling(&cost(1_600_001), [&off[0], &off[1], &Default::default()]).0, "insufficient");

    let diagnostic = std::array::from_fn::<_, 10, _>(|i| cost(if i < 8 { 900_000 } else { 400_000 }));
    assert_eq!(super::frame_ceiling(&cost(1_600_000), &diagnostic).0, "pass");
    assert_eq!(super::frame_ceiling(&cost(1_600_001), &diagnostic).0, "fail");
}

#[test]
fn fixed_timing_survives_optional_flip_loss() {
    let mut cap = measured_window();
    cap.faults.insert("accepted_flip_sequence");
    assert!(cap.rows.is_empty());
    let csv = measured_csv(&cap);
    assert_eq!(super::measure::Frames::from_csv(&csv, &cap).ok().unwrap().n, 8);
    cap.faults.insert("contradictory_detail_flip");
    assert_eq!(super::measure::Frames::from_csv(&csv, &cap).err(), Some("invalid_fixed_display_window"));
}

#[test]
fn quiet_control_keeps_exact_receipts_without_count_brackets() {
    let mut cap = measured_window();
    cap.meta.version = 3;
    cap.meta.level = 0;
    cap.meta.quiet = true;
    cap.meta.label = "Q0".into();
    cap.meta.series = super::Series::Diagnostic;
    for b in &mut cap.meta.boundaries {
        b.samples = [U; 2];
        b.width = U;
        b.miss = 6;
    }
    cap.reference.clear();
    let csv = measured_csv(&cap);
    assert!(super::measure::reference(&cap).is_empty());
    assert_eq!(super::measure::Frames::from_csv(&csv, &cap).ok().unwrap().n, 8);
    cap.meta.boundaries[9].shown = U;
    assert_eq!(super::measure::Frames::from_csv(&csv, &cap).err(), Some("missing_accepted_to_shown_edge"));
}

#[test]
fn changed_counter_breaks_only_its_adjacent_differences() {
    let mut cap = measured_window();
    let i = cap.meta.boundaries[4].samples[1] as usize;
    cap.reference[i][5] += 1;
    let result = super::measure::reference(&cap);
    assert_eq!(result.iter().filter(|r| r.status != "bracketed").map(|r| r.flip).collect::<Vec<_>>(), [95, 96]);
    assert_eq!(result[0].counts, [17, 13, 7, 3]);
}

#[test]
fn source_publication_sums_writer_balances_instead_of_current_queue() {
    let mut m = wire::Metadata { version: 3, ..Default::default() };
    m.status[0][..3].copy_from_slice(&[1, 100, 200]);
    m.status[1][..3].copy_from_slice(&[1, 110, 210]);
    for (i, a) in m.audit.iter_mut().enumerate() {
        a.present = true;
        a.precise = true;
        if i < 2 {
            a.writers.push([0, 5, 0, 6, 6, 0, 0, 0]);
            a.logical.push([0, 6, 6, 0, 0, 0]);
        } else {
            a.writers.push([0, 5, 0, 6, 0, 0, 0, 0]);
            a.writers.push([0, 8, 0, 4, 0, 4, 0, 0]);
            a.logical.push([0, 10, 10, 0, 0, 0]);
        }
    }
    let mut report = String::new();
    assert!(super::reconcile_executor(&mut report, "4-2", "L", &m));
    assert!(report.contains("queue=5,site=0,unpublished_start=6,unpublished_end=0,direct=0,published=6"));
    assert!(report.contains("queue=8,site=4,unpublished_start=0,unpublished_end=0,direct=4,published=4"));
}


#[test]
fn a2_decoded_dispatch_only_change_keeps_b4_unbracketed() {
    let mut cap = measured_window();
    cap.meta.label = "A2".into();
    let i = cap.meta.boundaries[4].samples[1] as usize;
    cap.reference[i][3] += 1;
    let result = super::measure::reference(&cap);
    assert_eq!(result.iter().filter(|r| r.status != "bracketed").map(|r| r.flip).collect::<Vec<_>>(), [95, 96]);
}

#[test]
fn frame_limit_includes_the_entry_control_and_keeps_equality_exact() {
    let cost = |ticks| super::measure::Cost {
        n: 8, interval_sum_ticks: Some(ticks), frequency: 10_000_000, ..Default::default()
    };
    let off = [cost(400_000), cost(800_000), cost(800_000), cost(800_000)];
    assert_eq!(super::frame_ceiling(&cost(1_400_000), off.each_ref()).0, "pass");
    assert_eq!(super::frame_ceiling(&cost(1_400_001), off.each_ref()).0, "fail");
    assert_eq!(super::frame_ceiling(&cost(1_400_001), &off[1..]).0, "pass");
}

#[test]
fn header_keeps_v3_readable_when_v4_is_current() {
    use super::super::{FILE_END, FILE_MAGIC, FOOTER_BYTES, PREFIX_BYTES, read_header};

    for version in [1_u32, 2, 3, 4] {
        let mut bytes = FILE_MAGIC.to_vec();
        bytes.extend(version.to_le_bytes());
        bytes.extend(96_u32.to_le_bytes());
        bytes.extend([0; 32]);
        bytes.extend(FILE_END);
        let length = PREFIX_BYTES + FOOTER_BYTES;
        bytes.extend(length.to_le_bytes());
        let header = read_header(&mut std::io::Cursor::new(bytes)).unwrap();
        assert_eq!(header.version, version);
        assert_eq!((header.detail_rows, header.history_rows, header.reference_samples), (0, 0, 0));
    }
}
