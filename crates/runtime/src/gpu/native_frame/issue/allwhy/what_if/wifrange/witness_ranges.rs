//! Inputs for the real range and backing producers. The fixtures never record outcomes.

use super::{At, Capture, Outcome, PredicateEdge, PredicateVisit, RangeRule as R, Rule, Scope, Watch, witnesses::{Memory, WORDS, audit_row}};
use crate::gpu::{desc::Vsharp, native_frame::{
    draw::witness_storage_binding,
    guest::{Addr, GuestReader, scalar_vsharp_range, scalar_vsharp_range_with},
    issue::arena::RangeSet,
    ranges::{self, GUEST_END, RecordedBindings, TableBackings},
}};
use rdna::analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource};
use std::cell::RefCell;

const TARGET: u64 = 0x3000;
const OTHER: u64 = 0x5000;

fn resource(kind: ResKind, dwords: Vec<Prov>, scalar: bool, won: Option<u32>) -> Resource {
    Resource {
        kind, dwords, scalar, proven_extent: won, read: true, written: false,
        formatted: false, atomic: false, table: None, extent: None, proven_index: 0,
        proven_voffset: 0, proven_soffset: 0,
    }
}

fn words(base: u64, count: u32, fields: u32) -> [Prov; 4] {
    [base as u32, (base >> 32) as u32, count, fields].map(Prov::Const)
}

fn buffer(base: u64, count: u32) -> Resource {
    resource(ResKind::Buffer, words(base, count, 3 << 28).to_vec(), false, None)
}

fn halves(ptr: Ptr, bias: u32) -> Vec<Prov> {
    vec![Prov::PtrLo(ptr.clone(), bias), Prov::PtrHi(ptr, bias)]
}

fn reader<'a, const OBSERVE: bool, W: Watch>(arena: &'a Memory, stale: &'a RangeSet, watch: W) -> GuestReader<'a, OBSERVE, W> {
    GuestReader { arena, stale, watch, unrun: None, blanket: false, log: None, sub: Some(5), lax: None }
}

fn guest_spans(watch: impl Watch) {
    for (base, len, fits) in [
        (0, 0, true), (0, GUEST_END, true), (0, GUEST_END + 1, false),
        (GUEST_END - 1, 0, true), (GUEST_END - 1, 1, true),
        (GUEST_END - 1, 2, false), (GUEST_END, 0, false), (u64::MAX, 1, false),
    ] {
        let result = ranges::guest_range_with(base, len, watch);
        assert_eq!(result.is_ok(), fits);
        assert_eq!(result, ranges::guest_range(base, len));
        ranges::observe_guest_range(None, Some(len), watch);
        ranges::observe_guest_range(Some(base), None, watch);
    }
    ranges::observe_guest_range(None, None, watch);

    // §7.2.1 clears the low two address bits. The single numeric boundary
    // is records <= remaining/max(1, stride), including stride zero.
    for stride in 0..=0x3fff {
        let base = GUEST_END - 0x5557;
        let aligned = base & !3;
        let count = ((GUEST_END - aligned) / u64::from(stride.max(1))) as u32;
        for (records, fits) in [(count, true), (count + 1, false)] {
            let raw = [base as u32, ((base >> 32) as u32) | stride << 16, records, 1 << 24];
            let v = Vsharp::decode(&raw);
            assert_eq!(scalar_vsharp_range(&v).is_ok(), fits);
            if [0, 1, 2, 0x1555, 0x2aaa, 0x3fff].contains(&stride) {
                assert_eq!(scalar_vsharp_range_with(&v, watch).is_ok(), fits);
                // Every mask of missing words, with its other fields fixed.
                for mask in 1..16 {
                    ranges::observe_scalar_span(std::array::from_fn(|i| (mask & (1 << i) == 0).then_some(raw[i])), watch);
                }
            }
        }
    }
}

fn vector_spans(watch: impl Watch) {
    let mut res = buffer(TARGET, 5);
    res.proven_index = u32::MAX;
    for proof in [None, Some(0), Some(7), Some(u32::MAX)] {
        res.proven_extent = proof;
        for select in 0..4 {
            for records in [0, 1, 0x5555_5555, 0xaaaa_aaaa, u32::MAX] {
                let v = Vsharp::decode(&[TARGET as u32, 0x3fff << 16, records, select << 28]);
                let bytes = ranges::linear_bytes_with(&v, || ranges::vector_access_with(&res, watch), watch);
                assert_eq!(bytes, ranges::linear_bytes(&v, ranges::vector_access(&res)));
                assert_eq!(bytes.is_some(), proof.is_some() || records == 0 || matches!(select, 0 | 3));
                for (count, control) in [(None, Some(v.raw[3])), (Some(records), None), (None, None)] {
                    ranges::observe_partial_vector_range(&res, [Some(v.raw[0]), Some(v.raw[1]), count, control], watch);
                }
            }
        }
    }
    for kind in [ResKind::Global, ResKind::Buffer, ResKind::Image, ResKind::ImageTable, ResKind::Sampler] {
        for size in [None, Some(0), Some(u64::MAX)] {
            let actual = ranges::require_bytes_with(size, kind, watch);
            assert_eq!(actual, ranges::require_bytes(size, kind));
            assert_eq!(actual.ok(), size);
        }
    }
}

fn bindings_and_backings(watch: impl Watch) {
    let source = words(WORDS, 64, 3 << 28);
    let p = halves(Ptr::Buffer(Box::new(source.clone()), 0), 0);
    let mut memory = Memory::new();
    memory.put(WORDS, &[TARGET as u32, 0]);
    let stale = RangeSet::default();
    let guest = reader::<true, _>(&memory, &stale, watch);
    let strict = reader::<false, _>(&memory, &stale, ());
    let long = buffer(TARGET, 256);
    let mut plan = Plan { resources: vec![
        resource(ResKind::Buffer, source.to_vec(), true, None),
        resource(ResKind::Buffer, vec![Prov::Const(0)], true, None),
        resource(ResKind::Buffer, vec![Prov::Unknown; 4], true, None),
        resource(ResKind::ImageTable, vec![Prov::Const(TARGET as u32), Prov::Const(0), Prov::Unknown, Prov::Const(3 << 28)], true, None),
        resource(ResKind::Buffer, words(OTHER, 32, 1 << 23).to_vec(), false, None),
        // (A swizzled V# read as a vector layout is refused as a target; a scalar one is a linear read, ISA 7.2.1, and would own OTHER beside the plain buffer.)
        resource(ResKind::Buffer, vec![Prov::Const(OTHER as u32), Prov::Const(1 << 31), Prov::Const(64), Prov::Const(3 << 28)], false, None),
        resource(ResKind::Sampler, vec![Prov::Const(0); 4], false, None),
        buffer(TARGET, 0), buffer(TARGET + 32, 8), long.clone(), long, buffer(OTHER, 64),
    ], ..Default::default() };
    let backing = plan.resources.len();
    plan.resources.push(resource(ResKind::Global, p.clone(), true, Some(15)));
    let no_backing = plan.resources.len();
    plan.resources.push(resource(ResKind::Global, p.clone(), true, Some(15)));
    plan.table_siblings = vec![(backing, BackingReach::End(31))];
    let watched = RecordedBindings::new(&plan);
    let canonical = RecordedBindings::new(&plan);
    let global = |proven, scalar, dwords| resource(ResKind::Global, dwords, scalar, proven);

    assert!(matches!(watched.pointer(&guest, &p, &[], 0), Ok((Addr::Known(TARGET), 0))));
    let wrong_off = halves(Ptr::Buffer(Box::new(source), 2), 0);
    assert!(watched.pointer(&guest, &wrong_off, &[], 0).is_err());
    assert!(matches!(watched.pointer(&guest, &[Prov::User(0), Prov::User(1)], &[1, 0], 0), Ok((Addr::Known(1), 0))));

    for (base, owns) in [(TARGET, true), (TARGET + 32, false), (TARGET + 48, true), (TARGET + 256, false), (WORDS, false)] {
        let actual = watched.target(&guest, &p, &[], 0, base);
        assert_eq!(actual.is_some(), owns, "target query at {base:#x}");
        assert_eq!(actual, canonical.target(&strict, &p, &[], 0, base));
    }
    // Same declaration in two slots; visit both orderings of the leaf rule.
    assert!(ranges::earliest_slot_with(9, Some(10), watch));
    assert!(!ranges::earliest_slot_with(10, Some(9), watch));

    for (res, table, expected) in [
        (plan.resources[backing].clone(), Some(Some(0)), Ok((0, Some(0)))),
        (plan.resources[backing].clone(), Some(Some(17)), Ok((TARGET, Some(17)))),
        (plan.resources[backing].clone(), Some(None), Ok((TARGET, None))),
        (plan.resources[backing].clone(), None, Ok((TARGET, Some(15)))),
        (global(Some(257), true, p.clone()), None, Err("buffer_access_outside_binding")),
        (global(None, false, halves(Ptr::Pc(TARGET + 1), 0)), None, Ok((TARGET + 1, Some(255)))),
        (global(None, false, halves(Ptr::Pc(GUEST_END - 1), 0)), None, Ok((GUEST_END - 1, None))),
        (global(None, false, halves(Ptr::Pc(GUEST_END - 1), 1)), None, Err("buffer_range_out_of_address_space")),
    ] {
        // Each resource carries its own provenance and pointer cache.
        let actual = RecordedBindings::new(&plan).global_range(&guest, &res, &[], 0, table).map_err(|why| why.verdict);
        let unchanged = RecordedBindings::new(&plan).global_range(&strict, &res, &[], 0, table).map_err(|why| why.verdict);
        assert_eq!(actual, expected);
        assert_eq!(actual, unchanged);
    }

    let mut gpu = RangeSet::default();
    gpu.add(WORDS, WORDS + 8);
    let gpu_reader = reader::<true, _>(&memory, &gpu, watch);
    let deferred = global(None, false, halves(Ptr::Buffer(Box::new(words(WORDS, 64, 3 << 28)), 0), 1));
    assert_eq!(RecordedBindings::new(&plan).global_range(&gpu_reader, &deferred, &[], 0, None).unwrap_err().verdict,
        crate::gpu::native_frame::compute::refusal::DESC_GPU_GLOBAL_POINTER);

    let mut unproved_memory = Memory::new();
    unproved_memory.put(WORDS, &[TARGET as u32, 0]);
    unproved_memory.holes.insert(WORDS, "fixture_saved_word_unproved");
    let lax = RefCell::default();
    let lax_reader = GuestReader { lax: Some(&lax), ..reader::<true, _>(&unproved_memory, &stale, watch) };
    let raw_pair = global(Some(15), false, vec![Prov::Mem(Ptr::Pc(WORDS), 0), Prov::Mem(Ptr::Pc(WORDS), 4)]);
    assert_eq!(RecordedBindings::new(&plan).global_range(&lax_reader, &raw_pair, &[], 0, None).unwrap(), (TARGET, Some(15)));
    assert_eq!(lax.borrow().len(), 1);

    let view = watched.target(&guest, &p, &[], 0, TARGET).unwrap();
    let other = watched.target(&guest, &p, &[], 0, OTHER).unwrap();
    let mut fold = TableBackings::new(&plan);
    fold.include_with(backing, 0, 0, watch);
    assert_eq!(fold.bytes_with(no_backing, watch), Ok(None));
    assert_eq!(fold.bytes_with(backing, watch), Ok(Some(Some(31))));
    fold.include_with(backing, 0, 1, watch);
    fold.declare_with(backing, TARGET, TARGET + 1, view, watch);
    fold.declare_with(backing, TARGET, 1, view, watch);
    fold.declare_with(backing, TARGET + 257, 0, view, watch);
    fold.declare_with(backing, TARGET + 16, 16, view, watch);
    fold.declare_with(backing, TARGET, 0, view, watch);
    assert_eq!(fold.bytes_with(backing, watch), Ok(Some(Some(32))));
    fold.declare_with(backing, OTHER, 0, other, watch);
    assert_eq!(fold.bytes_with(backing, watch), Err("buffer_binding_ambiguous"));
    assert_eq!(fold.bytes_with(backing, watch), fold.bytes(backing));

    for (reach, entries, declared, expected) in [
        (BackingReach::Empty, 0, false, Ok(Some(Some(0)))),
        (BackingReach::Unknown, 0, false, Ok(Some(None))),
        (BackingReach::Unknown, 1, true, Ok(Some(Some(64)))),
        (BackingReach::End(65), 2, true, Err("buffer_access_outside_binding")),
        (BackingReach::End(64), 3, true, Err("buffer_access_outside_binding")),
        (BackingReach::Empty, 134_217_727, false, Ok(Some(Some(4_294_967_264)))),
        (BackingReach::Empty, 134_217_728, false, Ok(Some(None))),
        (BackingReach::Empty, u64::MAX, false, Ok(Some(None))),
    ] {
        let other_plan = Plan { table_siblings: vec![(0, reach)], resources: vec![buffer(OTHER, 64)], ..Default::default() };
        let mut fold = TableBackings::new(&other_plan);
        fold.include_with(0, 0, entries, watch);
        if declared {
            fold.declare_with(0, OTHER, 0, other, watch);
        }
        let actual = fold.bytes_with(0, watch);
        assert_eq!(actual, expected);
        assert_eq!(actual, fold.bytes(0));
    }
}

fn storage_windows(watch: impl Watch) {
    let arena = Memory::new();
    for align in [1, 4, 16, 256, 1 << 33] {
        for cap in [16, 128 << 20, u64::MAX] {
            ranges::observe_missing_compute_storage(&arena, 1, align, cap, watch);
            for offset in [0, 1, align - 1, align, 1 << 32, u64::MAX - 1, u64::MAX] {
                let bias = offset % align;
                let to_cap = cap.saturating_sub(bias);
                for len in [1, to_cap, to_cap.saturating_add(1), u64::MAX - offset, u64::MAX]
                    .into_iter().filter(|&len| len != 0)
                {
                    let watched = witness_storage_binding(offset, len, align, cap, watch);
                    assert_eq!(watched, witness_storage_binding(offset, len, align, cap, ()));
                    let wide = u128::from(bias) + u128::from(len);
                    let fits = len <= u64::from(u32::MAX) && bias <= u64::from(u32::MAX) && wide <= u128::from(cap)
                        && u128::from(offset) + u128::from(len) <= u128::from(u64::MAX);
                    assert_eq!(watched.is_ok(), fits, "offset {offset}, length {len}, alignment {align}, cap {cap}");
                    if fits {
                        assert_eq!(watched.unwrap(), (offset - bias, wide as u64, bias as u32));
                    }
                }
            }
        }
    }
}

fn missing_table_source(watch: impl Watch) {
    let table = resource(ResKind::ImageTable,
        (0..4).map(|i| Prov::Mem(Ptr::Pc(WORDS), i * 4)).collect(), true, None);
    let plan = Plan {
        resources: vec![table, buffer(TARGET, 256)],
        table_backings: vec![(0, 1, 0)],
        table_siblings: vec![(1, BackingReach::Empty)],
        ..Default::default()
    };
    let memory = Memory::new();
    let stale = RangeSet::default();
    let guest = reader::<true, _>(&memory, &stale, watch);
    let bindings = RecordedBindings::new(&plan);
    let source = crate::gpu::native_frame::compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ());
    assert_eq!(source.err().unwrap().verdict, crate::gpu::native_frame::issue::seam::hole::ARENA_GAP);
}

pub(super) fn run(watch: impl Watch) {
    guest_spans(watch);
    watch.under_proof("shader_plan_and_command_path_are_available", || {
        vector_spans(watch);
        bindings_and_backings(watch);
    });
    storage_windows(watch);
    missing_table_source(watch);
}

#[test]
fn wifrange_scalar_target_linearity_rejects_a_precheck() {
    use ranges::TARGET_LINEAR;

    let at = At { queue: 3, submit: 5, packet: 0x110, seq: 11 };
    let memory = Memory::new();
    let stale = RangeSet::default();
    let strict = reader::<false, _>(&memory, &stale, ());
    let mut scope = Scope::default();
    let capture = Capture::new(at, &mut scope, 0);
    let guest = reader::<true, _>(&memory, &stale, &capture);

    let mut partial = buffer(TARGET, 8);
    partial.scalar = true;
    partial.dwords[1] = Prov::Unknown;
    partial.dwords[3] = Prov::Unknown;
    let plan = Plan { resources: vec![partial], ..Default::default() };
    assert_eq!(RecordedBindings::new(&plan).target(&guest, &[], &[], 0, TARGET), None);
    // This precheck tries to stand in for both consuming edges, using the
    // right predicate ID and the real covering partition from the missing V#.
    for pass in [true, false] {
        capture.record_predicate(R::TargetLinear, 0, Outcome::Exact(pass), None, None,
            PredicateVisit::Branch { id: TARGET_LINEAR, edge: PredicateEdge::of(pass) });
    }
    let checks = &scope.checks[&at];
    assert!(checks.iter().any(|check| check.rule == Rule::Range(R::TargetLinear)
        && matches!(check.predicate, Some(PredicateVisit::Partition { id: TARGET_LINEAR, .. }))
        && check.outcome == Outcome::Exact(true)));
    let rejection = audit_row(&scope, R::TargetLinear);
    assert_eq!(rejection.len(), 1);
    assert!(rejection[0].contains("diagnostic probes cannot supply"));

    for (kind, scalar) in [(ResKind::Buffer, true), (ResKind::ImageTable, false)] {
        for swizzle in [0, 1 << 31] {
            for tid in [0, 1 << 23] {
                for ty in 0..4 {
                    for reserved in 0..8 {
                        // Table 37 places the three unmapped bits in word 3 at 19, 20 and 25.
                        let control = (ty << 30) | (3 << 28) | tid | ((reserved & 3) << 19) | ((reserved & 4) << 23);
                        let mut dwords = words(TARGET, 8, control);
                        dwords[1] = Prov::Const(swizzle);
                        let plan = Plan { resources: vec![resource(kind, dwords.to_vec(), scalar, None)], ..Default::default() };
                        let mut scope = Scope::default();
                        let capture = Capture::new(at, &mut scope, 0);
                        let guest = reader::<true, _>(&memory, &stale, &capture);
                        let actual = RecordedBindings::new(&plan).target(&guest, &[], &[], 0, TARGET);
                        assert_eq!(actual, RecordedBindings::new(&plan).target(&strict, &[], &[], 0, TARGET));
                        let valid = ty == 0 && reserved == 0;
                        // (A scalar read ignores the layout bits, ISA 7.2.1: it is linear whatever they say.)
                        // (Both kinds here are read by the scalar decoder; `swizzle`, `tid` and `scalar` change nothing.)
                        let _ = (swizzle, tid, scalar);
                        let linear = true;
                        // (Nor does it read TYPE or the unlisted bits, ISA 7.2.1 "Other fields are ignored": the fields are recorded and decide nothing;
                        // covdesc2v2, COVDESC-0045.)
                        let _ = valid;
                        assert_eq!(actual.is_some(), linear);
                        let checks = &scope.checks[&at];
                        let branch = checks.iter().position(|check| check.rule == Rule::Range(R::TargetLinear));
                        assert!(branch.is_some(), "the linearity branch is recorded for every V# the scalar decoder reads");
                        if let Some(branch) = branch {
                            assert_eq!(checks[branch].predicate, Some(PredicateVisit::Branch {
                                id: TARGET_LINEAR, edge: PredicateEdge::of(linear),
                            }));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wifrange_backing_reach_requires_the_consumer() {
    use ranges::BACKING_REACH;

    let at = At { queue: 3, submit: 5, packet: 0x114, seq: 12 };
    let mut scope = Scope::default();
    let capture = Capture::new(at, &mut scope, 0);
    capture.under_proof("table_source_admits_fold", || {
        for (reach, entries) in [(BackingReach::Empty, 1), (BackingReach::Unknown, 1), (BackingReach::End(8), u64::MAX)] {
            let plan = Plan { table_siblings: vec![(0, reach)], resources: vec![resource(ResKind::Global, vec![], true, None)], ..Default::default() };
            TableBackings::new(&plan).include_with(0, 0, entries, &capture);
        }
    });
    assert!(scope.checks[&at].iter().all(|check| check.rule != Rule::Range(R::BackingReach)));
    assert_eq!(audit_row(&scope, R::BackingReach).len(), 1);

    let memory = Memory::new();
    let stale = RangeSet::default();
    let strict = reader::<false, _>(&memory, &stale, ());
    for (reach, entries, declared, bounded, expected) in [
        (BackingReach::Empty, 0, false, true, Some(0)),
        (BackingReach::Empty, 1, false, true, Some(32)),
        (BackingReach::End(64), 1, true, true, Some(64)),
        (BackingReach::End(64), u64::MAX, false, false, None),
        (BackingReach::Unknown, 0, false, false, None),
        (BackingReach::Unknown, 1, true, false, Some(64)),
    ] {
        let global = resource(ResKind::Global, vec![], true, None);
        let plan = Plan { table_siblings: vec![(0, reach)], resources: vec![global, buffer(TARGET, 64)], ..Default::default() };
        let mut fold = TableBackings::new(&plan);
        fold.include(0, 0, entries);
        if declared {
            let view = RecordedBindings::new(&plan).target(&strict, &[], &[], 0, TARGET).unwrap();
            fold.declare(0, TARGET, 0, view);
        }
        let mut observed = Scope::default();
        let capture = Capture::new(at, &mut observed, 0);
        let actual = fold.bytes_with(0, &capture);
        assert_eq!(actual, Ok(Some(expected)));
        assert_eq!(actual, fold.bytes(0));
        let branch = observed.checks[&at].iter().find(|check| check.rule == Rule::Range(R::BackingReach)).unwrap();
        assert_eq!(branch.predicate, Some(PredicateVisit::Branch {
            id: BACKING_REACH, edge: PredicateEdge::of(bounded),
        }));
    }
}

#[test]
fn wifrange_storage_probe_cannot_supply_discarded_window_branches() {
    let at = At { queue: 3, submit: 5, packet: 0x118, seq: 13 };
    let arena = Memory::new();
    let mut scope = Scope::default();
    let capture = Capture::new(at, &mut scope, 0);
    ranges::observe_missing_compute_storage(&arena, 1, 16, 16, &capture);
    // The window probe sees both sides of the range limit. The rejected
    // placement cannot use either calculation as its descriptor window.
    for len in [15, 16] {
        ranges::probe_storage_window(1, len, 16, 16, &capture);
    }
    let edges = scope.checks[&at].iter().filter_map(|check| match check.predicate {
        Some(PredicateVisit::Probe { edge, .. }) if check.rule == Rule::Range(R::StorageLimit) => Some(edge),
        _ => None,
    }).collect::<Vec<_>>();
    assert_eq!(edges, [PredicateEdge::Pass, PredicateEdge::Fail]);
    let rejection = audit_row(&scope, R::StorageLimit);
    assert_eq!(rejection.len(), 1);
    assert!(rejection[0].contains("diagnostic probes cannot supply"));

    let mut discarded = Scope::default();
    let capture = Capture::new(at, &mut discarded, 0);
    ranges::observe_missing_compute_storage(&arena, 1, 16, 16, &capture);
    for len in [15, 16] {
        let actual = ranges::storage_window_with(1, len, 16, 16, &capture);
        assert_eq!(actual, ranges::storage_window(1, len, 16, 16));
    }
    let rejection = audit_row(&discarded, R::StorageLimit);
    assert_eq!(rejection.len(), 1);
    assert!(rejection[0].contains("invalid predicate evidence"));

    let capture = Capture::new(at, &mut scope, 0);
    for len in [15, 16] {
        assert_eq!(witness_storage_binding(1, len, 16, 16, &capture), ranges::storage_window(1, len, 16, 16));
    }
    assert!(audit_row(&scope, R::StorageLimit).is_empty());
}

#[test]
fn wifrange_storage_end_partitions_only_windows_passing_earlier_guards() {
    let at = At { queue: 3, submit: 5, packet: 0x10c, seq: 10 };
    for (len, align, cap, classes) in [
        (0, 1, 16, 0), (17, 16, 16, 0), (1, 16, 0, 0),
        (0, 16, 16, 0), (1, 16, 15, 1), (16, 16, 16, 2),
        (1, 16, 16, 2), (u64::MAX, 16, u64::MAX, 2),
        (u64::from(u32::MAX), 1 << 33, u64::MAX, 1),
    ] {
        let mut scope = Scope::default();
        let capture = Capture::new(at, &mut scope, 0);
        ranges::observe_unplaced_storage(Some(len), align, cap, &capture);
        let end = scope.checks.values().flatten().find(|check| check.rule == Rule::Range(R::StorageEnd));
        match classes {
            0 => assert!(end.is_none()),
            1 => assert_eq!(end.unwrap().outcome, Outcome::Finite { encodings: 1, pass_bits: 1 }),
            _ => assert!(matches!(end.unwrap().outcome, Outcome::Relation { .. })),
        }
        let mut seen_pass = false;
        let mut seen_fail = false;
        let offsets = (0..=32).chain((u64::MAX - 32)..=u64::MAX)
            .chain([u64::MAX - u64::from(u32::MAX), u64::MAX - align + 1]);
        for offset in offsets.filter(|_| len > 0) {
            let bias = offset % align;
            let sum = u128::from(bias) + u128::from(len);
            let admitted = bias <= u64::from(u32::MAX) && sum <= u128::from(cap);
            let mut actual = Scope::default();
            let result = ranges::storage_window_with(offset, len, align, cap, &Capture::new(at, &mut actual, 0));
            assert_eq!(result, ranges::storage_window(offset, len, align, cap));
            let branch = actual.checks[&at].iter().find(|check| check.rule == Rule::Range(R::StorageEnd));
            assert_eq!(branch.is_some(), admitted, "offset={offset}, len={len}, align={align}, cap={cap}");
            if let Some(branch) = branch {
                let pass = sum <= u128::from(u64::MAX - (offset - bias));
                assert_eq!(branch.outcome, Outcome::Exact(pass));
                seen_pass |= pass;
                seen_fail |= !pass;
            }
        }
        assert_eq!((seen_pass, seen_fail), (classes != 0, classes == 2));
    }
}

#[test]
fn wifrange_storage_positive_needs_consumed_pass_and_nonempty_domain() {
    use ranges::{STORAGE_POSITIVE, STORAGE_POSITIVE_DOMAIN};

    let at = At { queue: 3, submit: 5, packet: 0x10c, seq: 10 };
    let mut scope = Scope::default();
    let capture = Capture::new(at, &mut scope, 0);
    // Even an offset with nonzero alignment bias cannot admit empty bindings.
    ranges::observe_unplaced_storage(Some(0), 16, 16, &capture);
    // Without a length or placement inputs there is no domain to credit.
    ranges::observe_unplaced_storage(None, 16, 16, &capture);
    assert!(scope.checks.values().flatten().next().is_none());

    let capture = Capture::new(at, &mut scope, 0);
    assert_eq!(witness_storage_binding(1, 1, 16, 16, &capture), Ok((0, 2, 1)));
    assert_eq!(audit_row(&scope, R::StoragePositive).len(), 1);

    let capture = Capture::new(at, &mut scope, 0);
    capture.record_predicate(R::StoragePositive, 1, Outcome::Finite { encodings: 1, pass_bits: 1 }, None, None,
        PredicateVisit::Partition { id: STORAGE_POSITIVE, proof: "unrelated_partition" });
    assert_eq!(audit_row(&scope, R::StoragePositive).len(), 1);

    let mut proof_only = Scope::default();
    ranges::observe_missing_compute_storage(&Memory::new(), 1, 16, 16, &Capture::new(at, &mut proof_only, 0));
    assert_eq!(audit_row(&proof_only, R::StoragePositive).len(), 1);
    let shadow = proof_only.checks[&at].iter().find(|check| check.rule == Rule::Range(R::StoragePositive)).unwrap();
    assert_eq!(shadow.predicate, Some(PredicateVisit::Partition { id: STORAGE_POSITIVE, proof: STORAGE_POSITIVE_DOMAIN }));
    assert_eq!(shadow.outcome, Outcome::Finite { encodings: 1, pass_bits: 1 });
    assert_eq!(witness_storage_binding(1, 1, 16, 16, &Capture::new(at, &mut proof_only, 0)), Ok((0, 2, 1)));
    assert!(audit_row(&proof_only, R::StoragePositive).is_empty());
}

#[test]
fn wifrange_global_pointer_branches_follow_ordered_guest_memory() {
    use crate::gpu::native_frame::{compute::refusal, issue::seam::hole};

    let source = words(WORDS, 8, 3 << 28);
    let res = resource(ResKind::Global, halves(Ptr::Buffer(Box::new(source), 0), 1), false, Some(1));
    let plan = Plan::default();
    let at = At { queue: 3, submit: 5, packet: 0x104, seq: 8 };
    let mut stale = RangeSet::default();
    stale.add(WORDS, WORDS + 8);

    // Same resource, same saved pointer and same writer. Only the presence
    // of the writer's proved copy changes. The ordered result supersedes
    // the saved bytes at WORDS, so using the saved pointer would fail here.
    let mut memory = Memory::new();
    memory.put(WORDS, &[OTHER as u32, 0]);
    memory.put(WORDS + 16, &[TARGET as u32, 0]);
    for output in [true, false] {
        if output {
            memory.forwarded.insert(WORDS, WORDS + 16);
            memory.forwarded.insert(WORDS + 4, WORDS + 20);
        } else {
            memory.forwarded.clear();
        }
        let mut scope = Scope::default();
        let capture = Capture::new(at, &mut scope, 0);
        let watched = reader::<true, _>(&memory, &stale, &capture);
        let strict = reader::<false, _>(&memory, &stale, ());
        let actual = RecordedBindings::new(&plan).global_range(&watched, &res, &[], 0, None)
            .map_err(|why| why.verdict);
        let unchanged = RecordedBindings::new(&plan).global_range(&strict, &res, &[], 0, None)
            .map_err(|why| why.verdict);
        assert_eq!(actual, unchanged);
        assert_eq!(actual, if output { Ok((TARGET + 1, Some(1))) } else { Err(refusal::DESC_GPU_GLOBAL_POINTER) });
        let checks = &scope.checks[&at];
        let pointer = checks.iter().filter(|check| check.rule == Rule::Range(R::GlobalPointer)
            && matches!(check.predicate, Some(PredicateVisit::Branch { .. }))).collect::<Vec<_>>();
        assert_eq!(pointer.len(), 1);
        assert_eq!(pointer[0].predicate, Some(PredicateVisit::Branch {
            id: "resolved_guest_pointer", edge: PredicateEdge::of(output),
        }));
        assert_eq!(pointer[0].outcome, Outcome::Exact(output));
        let shadow = checks.iter().find(|check| check.rule == Rule::Range(R::GlobalPointer)
            && matches!(check.predicate, Some(PredicateVisit::Partition { id: "resolved_guest_pointer", .. })));
        assert_eq!(shadow.map(|check| check.outcome), (!output).then_some(Outcome::Finite { encodings: 3, pass_bits: 1 }));
        let bias = checks.iter().find(|check| check.rule == Rule::Range(R::GlobalBias)).unwrap();
        if !output {
            assert_eq!(bias.outcome, Outcome::UnsignedWindow { lo: 0, hi: GUEST_END - 2, max: GUEST_END - 1 });
            assert!(matches!(bias.predicate, Some(PredicateVisit::Partition { id: "biased_guest_address_fits", .. })));
        }
    }

    let mut scope = Scope::default();
    let missing = Memory::new();
    let capture = Capture::new(at, &mut scope, 0);
    let unstale = RangeSet::default();
    let reader = reader::<true, _>(&missing, &unstale, &capture);
    assert_eq!(RecordedBindings::new(&plan).global_range(&reader, &res, &[], 0, None)
        .unwrap_err().verdict, hole::ARENA_GAP);
    let check = scope.checks[&at].iter().find(|check| check.rule == Rule::Range(R::GlobalPointer)).unwrap();
    assert_eq!(check.predicate, Some(PredicateVisit::Branch { id: "resolved_guest_pointer", edge: PredicateEdge::Fail }));
}

#[test]
fn wifrange_partial_vector_partition_evaluates_every_feasible_select_and_count_class() {
    let at = At { queue: 3, submit: 5, packet: 0x108, seq: 9 };
    let mut res = buffer(TARGET, 5);
    for proof in [None, Some(0), Some(u32::MAX)] {
        res.proven_extent = proof;
        for records in [None, Some(0), Some(69)] {
            for control in [None, Some(0), Some(1 << 28), Some(2 << 28), Some(3 << 28)] {
                let mut scope = Scope::default();
                let capture = Capture::new(at, &mut scope, 0);
                ranges::observe_partial_vector_range(&res, [Some(TARGET as u32), None, records, control], &capture);
                let check = scope.checks[&at].iter().find(|check| check.rule == Rule::Range(R::LinearReach)).unwrap();
                assert!(matches!(check.predicate, Some(PredicateVisit::Partition { id: "linear_bytes", .. })));
                let Outcome::Finite { encodings, pass_bits } = check.outcome else {
                    panic!("expected finite Table 35 classes");
                };
                let counts = records.map_or(vec![0, 1], |records| vec![records]);
                let controls = control.map_or(vec![0, 1 << 28, 2 << 28, 3 << 28], |control| vec![control]);
                assert_eq!(usize::from(encodings), counts.len() * controls.len());
                for (i, (count, control)) in counts.iter().flat_map(|&count| {
                    controls.iter().map(move |&control| (count, control))
                }).enumerate() {
                    for word1 in [0, 0x3fff << 16] {
                        let v = Vsharp::decode(&[TARGET as u32, word1, count, control]);
                        let actual = ranges::linear_bytes(&v, ranges::vector_access(&res)).is_some();
                        assert_eq!(pass_bits & (1 << i) != 0, actual);
                    }
                }
            }
        }
    }

    // A known swizzle or ADD_TID bit excludes the linear branch even
    // when the other word is missing. A known invalid type does so too.
    for words in [
        [None, Some(1 << 31), None, None],
        [None, None, None, Some(1 << 23)],
        [None, None, None, Some(1 << 30)],
    ] {
        let mut scope = Scope::default();
        ranges::observe_partial_vector_range(&res, words, &Capture::new(at, &mut scope, 0));
        assert!(!scope.checks.contains_key(&at));
    }
}
