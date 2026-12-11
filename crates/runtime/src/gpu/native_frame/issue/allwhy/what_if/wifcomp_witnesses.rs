use super::*;
use crate::gpu::native_frame::{compute, copyproof, fillproof, fmtbuf, issue::sched, regs::{Regs, Space}};
use std::collections::{BTreeMap, BTreeSet};

const AT: At = At { queue: 1, submit: 2, seq: 3, packet: 0x1000 };

#[derive(Default)]
struct Samples {
    pass: BTreeSet<&'static str>,
    fail: BTreeSet<&'static str>,
    assumed_pass: BTreeSet<&'static str>,
    assumed_fail: BTreeSet<&'static str>,
    domains: BTreeSet<&'static str>,
}

#[derive(Default)]
struct Witnesses(BTreeMap<&'static str, Samples>);

impl Witnesses {
    fn visit(&mut self, rule: Rule, outcome: Outcome, fixture: &'static str) {
        let samples = self.0.entry(rule.metadata().0).or_default();
        match outcome {
            Outcome::Exact(true) | Outcome::Selector { taken: true, .. } => samples.pass.insert(fixture),
            Outcome::Exact(false) | Outcome::Selector { taken: false, .. } => samples.fail.insert(fixture),
            Outcome::Assumed { pass: true, .. } => samples.assumed_pass.insert(fixture),
            Outcome::Assumed { pass: false, .. } => samples.assumed_fail.insert(fixture),
            Outcome::WifComp(_) | Outcome::Finite { .. } | Outcome::MaskEqual { .. }
                | Outcome::Interval { .. } | Outcome::MaskedInterval { .. } | Outcome::ZeroDepends => samples.domains.insert(fixture),
            _ => false,
        };
    }

    fn scope(&mut self, scope: &Scope, fixture: &'static str) {
        for check in scope.checks.values().flatten() {
            self.visit(check.rule, check.outcome, fixture);
        }
    }
}

#[test]
fn catalogue_requires_witnesses_or_named_residuals() {
    let witnesses = fixtures();
    let mut seen = BTreeSet::new();
    let mut missing = Vec::new();
    let (mut witnessed, mut residual, mut live) = (0, 0, 0);
    for line in CATALOGUE.lines().skip(1) {
        let Some(row) = CatalogueRow::parse(line) else {
            missing.push(format!("malformed row: {line}"));
            continue;
        };
        if !seen.insert(row.id) || row.id.is_empty() || row.owner.is_empty() || row.source.is_empty() || row.prerequisite.is_empty() {
            missing.push(format!("{}: duplicate ID or missing provenance", row.id));
        }
        if !matches!(row.mode, "E" | "P" | "V" | "G" | "T" | "T/V") {
            missing.push(format!("{}: invalid evaluation mode {}", row.id, row.mode));
        }
        match row.status {
            "residual" if !row.detail.is_empty() && row.detail != "-" => {
                residual += 1;
            }
            "live-only" if row.detail.contains("replay=") && row.detail.contains("live=") => {
                if witnesses.0.contains_key(row.id) {
                    missing.push(format!("{}: live-only rule emitted by a replay fixture", row.id));
                }
                live += 1;
            }
            // Dispatch-side rows have their own stricter audit below.
            "native" => {}
            "paired" => {
                let Some(samples) = witnesses.0.get(row.id) else {
                    missing.push(format!("{}: no fixture visited this check", row.id));
                    continue;
                };
                let mode_ok = match row.mode {
                    "V" => samples.domains.contains(row.detail),
                    "P" => samples.assumed_pass.contains(row.detail) && samples.assumed_fail.contains(row.detail),
                    "E" | "G" => true,
                    _ => false,
                };
                if !samples.pass.contains(row.detail) || !samples.fail.contains(row.detail) || !mode_ok {
                    missing.push(format!("{}: {} lacks its {} pass/fail evidence (pass={:?}, fail={:?}, domain={:?}, assumed_pass={:?}, assumed_fail={:?})",
                        row.id, row.detail, row.mode, samples.pass, samples.fail, samples.domains, samples.assumed_pass, samples.assumed_fail));
                } else {
                    witnessed += 1;
                }
            }
            _ => missing.push(format!("{}: status needs a fixture or a named exclusion", row.id)),
        }
    }
    for id in witnesses.0.keys().filter(|id| !seen.contains(*id)) {
        missing.push(format!("{id}: fixture rule absent from catalogue"));
    }
    assert!(missing.is_empty(), "wifcomp audit missing:\n{}", missing.join("\n"));
    println!("wifcomp audit: {} rules, {witnessed} paired, {residual} residual, {live} live-only", seen.len());
}

#[derive(Default, Debug)]
struct NativeSamples {
    pass: bool,
    fail: bool,
    domain: bool,
    assumed_pass: bool,
    assumed_fail: bool,
    tainted_pass: bool,
    tainted_fail: bool,
    branches: BTreeSet<(bool, &'static str)>,
}

impl NativeSamples {
    fn observe(&mut self, visit: &super::super::Check) {
        if !visit.native_predicate {
            return;
        }
        if let Outcome::Selector { taken, route } = visit.outcome {
            self.branches.insert((taken, route));
        }
        match visit.outcome {
            Outcome::Exact(true) | Outcome::Selector { taken: true, .. } => self.pass = true,
            Outcome::Exact(false) | Outcome::Selector { taken: false, .. } => self.fail = true,
            Outcome::Assumed { pass: true, .. } => self.assumed_pass = true,
            Outcome::Assumed { pass: false, .. } => self.assumed_fail = true,
            Outcome::Tainted { pass: true, .. } => self.tainted_pass = true,
            Outcome::Tainted { pass: false, .. } => self.tainted_fail = true,
            Outcome::WifComp(_) | Outcome::Finite { .. } | Outcome::MaskEqual { .. }
                | Outcome::Interval { .. } | Outcome::MaskedInterval { .. } => self.domain = true,
            _ => {}
        }
    }
}

fn names_absent_input(detail: &str) -> bool {
    detail.strip_prefix("absent=").and_then(|detail| detail.split_once(" | from="))
        .is_some_and(|(input, source)| {
            let input = input.trim().to_ascii_lowercase();
            !input.is_empty()
                && !["witness", "fixture", "result pair", "recording attempt"].into_iter().any(|term| input.contains(term))
                && source.split_once(": ").is_some_and(|(kind, producer)| {
                    matches!(kind, "save" | "producer" | "readback") && !producer.trim().is_empty()
                })
        })
}

fn dispatch_row(row: &CatalogueRow<'_>) -> bool {
    let file = row.owner.split_once("::").map(|(file, _)| file);
    matches!(file, Some("compute.rs" | "compute/survey.rs" | "compute/overwrite.rs"))
}

#[test]
fn dispatch_native_predicate_audit() {
    use crate::gpu::native_frame::compute_tests::seam_consumer::dispatch_witnesses;
    let mut evidence = BTreeMap::<_, NativeSamples>::new();
    dispatch_witnesses::fixtures(|scope| {
        for visit in scope.checks.values().flatten() {
            evidence.entry(visit.rule.metadata().0).or_default().observe(visit);
        }
    });
    let mut unresolved = Vec::new();
    let (mut paired, mut residual) = (0, 0);
    for row in CATALOGUE.lines().skip(1).filter_map(CatalogueRow::parse).filter(dispatch_row) {
        match row.status {
            "native" => {
                paired += 1;
                let entry = evidence.get(row.id);
                let satisfies = entry.is_some_and(|s| {
                    let pair = s.pass && s.fail;
                    let tainted_pair = s.tainted_pass && s.tainted_fail;
                    let reached = |pass, fail| s.branches.contains(&(true, pass)) && s.branches.contains(&(false, fail));
                    match row.id {
                        "dispatch.resource.table_address" => return reached("table_address_resolved", "table_address_refused"),
                        "dispatch.resource.table_words" => return reached("table_words_read", "table_word_read_refused"),
                        "dispatch.resource.table_selection" => return reached("table_selected_binding", "table_selected_null")
                            && s.branches.contains(&(false, "table_selected_outside_extent")),
                        "dispatch.resource.buffer_range" => return s.domain && reached("buffer_range_accepted", "buffer_range_refused"),
                        "dispatch.resource.buffer_place" => return reached("global_pointer_mapped", "global_pointer_unmapped"),
                        "dispatch.overwrite.rectangles" => return reached("overwrite_level_has_rectangles", "overwrite_level_has_no_rectangles"),
                        "dispatch.overwrite.whole" => return reached("overwrite_whole_origin_launch", "overwrite_launch_refused"),
                        "dispatch.overwrite.arm" | "dispatch.overwrite.done" => return reached("overwrite_notify", "overwrite_skip_notify"),
                        _ => {}
                    }
                    match row.mode {
                        "T" => tainted_pair,
                        "T/V" => pair && tainted_pair && s.domain,
                        // These V predicates have full finite or proved partitions
                        // exercised in the named fixture. The other V rules also
                        // emit an interval, mask or finite-domain replay visit.
                        "V" if row.id == "dispatch.partial_enable" => pair,
                        "V" => pair && s.domain,
                        "P" if matches!(row.id, "dispatch.packet_decode" | "dispatch.indirect.placement"
                            | "dispatch.indirect.writer" | "dispatch.resource.sampler_view") => pair,
                        "P" => pair && s.assumed_pass && s.assumed_fail,
                        _ => pair,
                    }
                });
                if !satisfies {
                    unresolved.push(format!("{}: {} native witnesses {:?}", row.id, row.mode, entry));
                }
            }
            "residual" => {
                residual += 1;
                if !names_absent_input(row.detail) {
                    unresolved.push(format!("{}: residual requires an absent input and its source", row.id));
                }
            }
            _ => {}
        }
    }
    assert_eq!(paired + residual, 55, "dispatch residual inventory changed");
    assert!(unresolved.is_empty(), "dispatch audit open:\n{}", unresolved.join("\n"));
}

#[test]
fn dispatch_audit_rejects_unmarked_outcomes_and_unnamed_residuals() {
    let mut scope = Scope::default();
    scope.check(AT, Check::PacketDecode.rule(), 0, Outcome::Exact(true), None);
    scope.check(AT, Check::PacketDecode.rule(), 0, Outcome::Exact(false), None);
    let mut samples = NativeSamples::default();
    for visit in &scope.checks[&AT] {
        samples.observe(visit);
    }
    assert!(!samples.pass && !samples.fail);
    assert!(!names_absent_input("witness missing"));
    assert!(!names_absent_input("absent=device pointer"));
    assert!(!names_absent_input("absent=fixture | from=producer: native recorder"));
    assert!(!names_absent_input("absent= | from=readback: resolver"));
    assert!(names_absent_input("absent=resolved T# | from=readback: resolver"));
}

fn fixtures() -> Witnesses {
    let mut book = Witnesses::default();
    packet_witnesses(&mut book);
    cp_overlap_witnesses(&mut book);
    dma_mapping_witnesses(&mut book);
    fabricated_texel_and_sgpr_reports(&mut book);
    copyproof::copy_operand_witnesses(|scope| book.scope(&scope, "copy_operand_witnesses"));
    let mut fill = Vec::new();
    fillproof::fill_operand_witnesses(
        |check, outcome| book.visit(check.rule(), outcome, "fill_operand_witnesses"),
        |scope| fill.push(scope),
    );
    for scope in &fill {
        book.scope(scope, "fill_operand_witnesses");
    }
    super::tests::dma_source_variants_keep_the_checks_after_the_first_refusal_fixture(|scope| book.scope(scope, "dma_source_forms"));
    super::tests::storage_limits_alignments_and_null_offer_follow_fabricated_reports_fixture(|scope| book.scope(scope, "storage_reports"));
    super::tests::cp_queue_and_heap_each_require_their_reported_support_fixture(|scope| book.scope(scope, "cp_reports"));
    super::tests::wait_timeout_reports_dma_range_coverage_without_proving_completion_fixture(|scope| book.scope(scope, "dma_wait_range"));
    book
}

fn packet_witnesses(book: &mut Witnesses) {
    let mut regs = Regs::new();
    for axis in 0..3 {
        regs.set(Space::Sh, compute::REG_START_X + axis, 0);
        regs.set(Space::Sh, compute::REG_NUM_THREAD_X + axis, 1);
    }
    let mut scope = Scope::default();
    let en = compute::INITIATOR_COMPUTE_SHADER_EN;
    let thread = compute::INITIATOR_USE_THREAD_DIMENSIONS;
    let packet = compute::DispatchPacket { groups: Some([19, 1, 1]), indirect: None, initiator: en | thread, predicated: false };
    compute::what_if_packet(AT, &regs, &Err("fixture_short_header"), Some([16; 3]), &mut scope);
    for count in 0..32 {
        regs.set(Space::Sh, compute::REG_RSRC2, count << 1);
        for start in [0, 2, 3, 18, 19, 20, u32::MAX] {
            regs.set(Space::Sh, compute::REG_START_X, start);
            for local in [1, 2, 3, 0x1_0001] {
                regs.set(Space::Sh, compute::REG_NUM_THREAD_X, local);
                compute::what_if_packet(AT, &regs, &Ok(packet.clone()), Some([16; 3]), &mut scope);
            }
        }
    }
    for (init, predicated) in [(0, false), (en, true), (en | (1 << 31), false)] {
        let packet = compute::DispatchPacket { initiator: init, predicated, ..packet.clone() };
        compute::what_if_packet(AT, &regs, &Ok(packet), Some([16; 3]), &mut scope);
    }
    // Project absent register words onto their encoded fields.
    for register in [compute::REG_START_X, compute::REG_NUM_THREAD_X, compute::REG_RSRC2] {
        regs.unprove_addr(0xb000 + 4 * register);
    }
    compute::what_if_packet(AT, &regs, &Ok(packet), Some([16; 3]), &mut scope);
    assert!(scope.checks[&AT].iter().any(|row|
        row.rule == Check::UserSgprs.rule() && row.outcome == Outcome::Finite { encodings: 32, pass_bits: 0x1ffff }));
    book.scope(&scope, "packet_operands");
}

fn dma_mapping_witnesses(book: &mut Witnesses) {
    use crate::gpu::native_frame::{
        effects::SparseHost, issue::allwhy::CollectWithWhatIf, reader::{CommandCtx, CommandHook, Reader},
    };
    use crate::hle::libs::agc_cmd::op;
    use std::sync::{Arc, Mutex};

    struct Hook(Arc<Mutex<Scope>>);
    impl CommandHook for Hook {
        fn command(&mut self, _: &CommandCtx) {}
        fn what_if_dma_check(&mut self, at: At, check: Check, part: u8, value: Outcome, operand: Option<u64>) {
            note(&mut self.0.lock().unwrap(), at, check, part, value, operand);
        }
    }
    let run = |src, dst, mapped_end, control, bytes| {
        let host = Arc::new(SparseHost::new());
        let stream = 0x10_0000;
        host.set_limits(u64::MAX, mapped_end);
        host.put(src, &[7u32]);
        host.put(dst, &[11u32]);
        host.put(stream, &[(3 << 30) | (5 << 16) | (op::DMA_DATA << 8), control, src as u32, 0, dst as u32, 0, bytes]);
        let scope = Arc::new(Mutex::new(Scope::default()));
        let mut reader = Reader::<CollectWithWhatIf>::with_diagnostics("dma-map-witness", 1, true, host.clone(), Default::default());
        reader.hook = Some(Box::new(Hook(scope.clone())));
        reader.run(stream, 7);
        drop(reader);
        let scope = Arc::try_unwrap(scope).ok().unwrap().into_inner().unwrap();
        (scope, host.get(dst))
    };

    let dst = 0x30_0000;
    let cutoff = dst;
    for (src, pass) in [(0x20_0000, true), (0x35_0000, false)] {
        let (shadow, data) = run(src, dst, cutoff, 0, 4);
        assert_eq!(data, 11);
        let row = |scope: &Scope| scope.checks.values().flatten()
            .find(|visit| visit.rule == Check::DmaSrcMap.rule()).unwrap().outcome;
        assert_eq!(row(&shadow), Outcome::Assumed { pass, proof: "dma_destination_mapped_with_same_range" });
        book.scope(&shadow, "dma_mapping");
        let (actual, data) = run(src, dst, dst + 4, 0, 4);
        assert_eq!(row(&actual), Outcome::Exact(pass));
        assert_eq!(data, if pass { 7 } else { 11 });
        book.scope(&actual, "dma_mapping");
    }
    for selector in 0..4 {
        for bytes in [0, 4] {
            let (scope, _) = run(0x20_0000, dst, dst + 4, selector << 20, bytes);
            book.scope(&scope, "dma_mapping");
        }
    }
}

fn cp_overlap_witnesses(book: &mut Witnesses) {
    use crate::gpu::native_frame::issue::seam::BufRef;
    use ash::vk::{Buffer, Handle};

    let buffer = Buffer::from_raw(1);
    let interior = 0x89ab_cdec;
    let mut scope = Scope::default();
    let destination = Ok((interior, Some(buffer)));
    sched::what_if_copy(&mut scope, AT, 4, Err("fixture_source_unplaced"), destination);
    let domain = Domain::CopyPlacement { len: 4, held: Some(interior) };
    assert!(domain.template("overlap").contains(&format!("missing_offset_in_{interior}..={interior}")));
    assert!(scope.checks[&AT].iter().any(|row|
        row.rule == Rule::CopyOverlap && row.outcome == Outcome::WifComp(domain)));
    for (offset, allocation) in [
        (0, buffer), (0x5555_5554, buffer), (0xaaaa_aaa8, buffer), (u64::MAX - 7, buffer),
        (interior - 4, buffer), (interior, buffer), (interior + 4, buffer), (interior, Buffer::from_raw(2)),
    ] {
        sched::what_if_copy(&mut scope, AT, 4, Ok(BufRef { buffer: allocation, offset, len: 4 }), destination);
        let row = scope.checks[&AT].iter().rev().find(|row| row.rule == Rule::CopyOverlap).unwrap();
        assert_eq!(row.outcome, Outcome::Exact(offset != interior || allocation != buffer));
    }
    for remainder in 0..4 {
        let src = Ok(BufRef { buffer, offset: 8 + remainder, len: 4 });
        let dst = Ok((64 + remainder, Some(buffer)));
        sched::what_if_copy(&mut scope, AT, 4, Err("fixture_source_unplaced"), dst);
        let outcome = |scope: &Scope, rule| scope.checks[&AT].iter().rev().find(|row| row.rule == rule).unwrap().outcome;
        assert_eq!(outcome(&scope, Rule::CopyTargetAlignment),
            Outcome::Assumed { pass: remainder == 0, proof: "source_placed_with_same_extent" });
        sched::what_if_copy(&mut scope, AT, 4, src, Err("fixture_destination_unplaced"));
        assert_eq!(outcome(&scope, Rule::CopySourceAlignment),
            Outcome::Assumed { pass: remainder == 0, proof: "destination_placed_with_same_extent" });
        sched::what_if_copy(&mut scope, AT, 4, src, dst);
        assert_eq!(outcome(&scope, Rule::CopyTargetAlignment), Outcome::Exact(remainder == 0));
        assert_eq!(outcome(&scope, Rule::CopySourceAlignment), Outcome::Exact(remainder == 0));
    }
    sched::what_if_copy(&mut scope, AT, 0, Err("fixture_empty"), destination);
    book.scope(&scope, "cp_copy_placements");
}

fn fabricated_texel_and_sgpr_reports(book: &mut Witnesses) {
    use crate::gpu::{desc::Vsharp, offer::{Offer, Report, SGPR_WINDOW_BYTES}};
    use rdna::translate::{NumClass, fmtplan::TexelAccess};

    let mut scope = Scope::default();
    for limit in [SGPR_WINDOW_BYTES - 1, SGPR_WINDOW_BYTES, SGPR_WINDOW_BYTES + 1] {
        let mut report = Report::everything();
        report.limits.max_uniform_buffer_range = limit as u32;
        let offer = Offer::from_report(report);
        let mut trace = Trace::<true>::new(Some(&mut scope), AT);
        trace.sgpr_window(Some(&offer));
        assert_eq!(offer.sgpr_window_refusal().is_none(), limit >= SGPR_WINDOW_BYTES);
        assert!(trace.has_outcome(Check::SgprWindow, Outcome::Exact(limit >= SGPR_WINDOW_BYTES)));
    }
    // GFX10_FORMAT_8_8_8_8_UNORM is 56, which fits V# FORMAT's seven
    // bits (RDNA2 ISA Table 37, Mesa gfx10-rsrc.json GFX10_FORMAT).
    let v = Vsharp::decode(&[0, 4 << 16, 4, (56 << 12) | u32::from(fmtbuf::IDENTITY)]);
    for storage in [false, true] {
        let access = TexelAccess { pc: 0, res: 0, store: storage, class: NumClass::Any, comps: 4, idxen: true,
            offset: 0, dynamic: false, own_format: None };
        for (max, align, offset, supported, lead) in [
            (3, 4, 4, true, Some(0)),
            (4, 4, 4, true, Some(0)),
            (5, 8, 4, true, Some(1)),
            (6, 8, 2, true, None),
            (5, 4, 4, false, Some(0)),
        ] {
            let mut limits = fmtbuf::Limits::GUARANTEED;
            limits.max_texel_elements = max;
            limits.uniform_align = align;
            limits.storage_align = align;
            let mut scope = Scope::default();
            let mut trace = Trace::<true>::new(Some(&mut scope), AT);
            let supports = |_, _| supported;
            let got = fmtbuf::texel_view_with(&limits, &supports, &v, &[&access], NumClass::Any, storage, 4, 16, offset,
                |checks| trace.texel_view(0, checks, false));
            assert_eq!(got, fmtbuf::texel_view(&limits, &supports, &v, &[&access], NumClass::Any, storage, 4, 16, offset));
            let can_bind_view = supported && lead.is_some_and(|lead| 4 + lead <= max);
            assert_eq!(matches!(got, Ok((fmtbuf::TexelBind::View { .. }, _, _))), can_bind_view);
            assert!(trace.has_outcome(Check::TexelFeature, Outcome::Exact(supported)));
            assert!(trace.has_outcome(Check::TexelAlignment, Outcome::Exact(lead.is_some())));
            let extent = lead.map_or(Outcome::NotApplicable("aligned_view_offset_absent"), |lead| Outcome::Exact(4 + lead <= max));
            assert!(trace.has_outcome(Check::TexelExtent, extent));
            book.scope(&scope, "fabricated_device_reports");
        }
    }
    book.scope(&scope, "fabricated_device_reports");
}
