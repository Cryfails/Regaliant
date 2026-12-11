use super::*;
use crate::mem::{PAGE, PROT_GPU_READ};
use rdna::seal::WitnessBatch;

pub(crate) fn map_batches() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let mut version = 0;
    let mut input = |row, class, domain| {
        version += 1;
        Input {
            row, class, scenario: "map_domain",
            occurrence: Occurrence { command: version, version, generation: version },
            run: Run::Fixture,
            provenance: Provenance::Varied {
                domain, representative: class, preserved: "half-open guest and physical intervals",
            },
            device_offer: 0,
            specialization: "kernel map and allocation predicates",
        }
    };

    let direct = |physical, end| Some(BackingMapping {
        kind: VmaKind::Direct, prot: PROT_GPU_READ, physical, end,
    });
    let first = direct(Some(0), PAGE);
    let consecutive = direct(Some(PAGE), PAGE * 2);
    let different = direct(Some(PAGE * 3), PAGE * 2);
    let missing_offset = direct(None, PAGE);
    let overflowing = direct(Some(u64::MAX), PAGE);
    let inaccessible = first.map(|row| BackingMapping { prot: 0, ..row });
    let mut check = |class, end, maps: [Option<BackingMapping>; 2], allocation, pass| {
        let identity = input(BACKING_ROW, class, "ordered direct backing operands");
        let mut seen = 0;
        let mut run = |evaluation: &mut Evaluation<'_, On>| mem::check_direct_backing(
            evaluation, 0, end, |at| {
                seen += 1;
                maps[usize::from(at != 0)]
            }, |_, _| allocation, |_| true,
        );
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || identity);
        assert_eq!(run(&mut evaluation).result().is_ok(), pass, "{class}");
        drop(evaluation);
        assert_eq!(seen, match class {
            "empty_or_reversed" => 0,
            "nonempty_direct" | "continuity_offset_overflow" | "discontinuous_physical_range" => 2,
            _ => 1,
        }, "{class}");
        let off = mem::check_direct_backing(&mut Evaluation::<Off>::off(), 0, end,
            |at| maps[usize::from(at != 0)], |_, _| allocation, |_| true);
        assert_eq!(off.result().is_ok(), pass, "{class}");
    };

    // Resolve the ordered guards in their evaluation order. A case
    // reaches a later guard only after every earlier guard accepts it.
    check("empty_or_reversed", 0, [None, None], None, false);
    check("missing_or_nonadvancing_mapping", PAGE, [None, None], None, false);
    check("missing_or_nonadvancing_mapping", PAGE, [direct(Some(0), 0), None], None, false);
    for kind in [VmaKind::Reserved, VmaKind::Flexible, VmaKind::Module, VmaKind::Internal] {
        let other = first.map(|row| BackingMapping { kind, ..row });
        check("non_direct_kind", PAGE, [other, None], None, false);
    }
    check("no_protection", PAGE, [inaccessible, None], None, false);
    check("unknown_physical_offset", PAGE, [missing_offset, None], None, false);
    check("continuity_offset_overflow", 2 * PAGE, [overflowing, consecutive], None, false);
    check("discontinuous_physical_range", 2 * PAGE, [first, different], None, false);
    check("physical_end_overflow", PAGE, [overflowing, None], None, false);
    check("allocation_lifetime_not_shared", PAGE, [first, None], None, false);
    check("nonempty_direct", 2 * PAGE, [first, consecutive], Some((1, 0)), true);

    let mut compare = |first: &[Span], second: &[Span], overlap| {
        let class = if first.is_empty() || second.is_empty() { "one_set_empty" }
            else if overlap { "positive_intersection" } else { "disjoint_including_touching" };
        let identity = input(ALIAS_ROW, class, "legal half-open physical range arrangements");
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || identity);
        let check = mem::check_direct_physical_alias(&mut evaluation, first.iter().copied(),
            || second.iter().copied().enumerate());
        assert_eq!(check.existing().is_some(), overlap);
        let off = mem::direct_physical_alias(first.iter().copied(),
            || second.iter().copied().enumerate());
        assert_eq!(check.existing(), off.existing());
    };
    compare(&[], &[(0, 1)], false);
    compare(&[(0, 1)], &[], false);
    compare(&[(0, 1), (2, 3)], &[(1, 2), (2, 4)], true);
    // Four ordered endpoint ranks realize every weak ordering of two
    // positive-width intervals. The test oracle uses discrete membership.
    for a in 0..4 {
        for b in a + 1..4 {
            for c in 0..4 {
                for d in c + 1..4 {
                    compare(&[(a * PAGE, b * PAGE)], &[(c * PAGE, d * PAGE)],
                        (a..b).any(|offset| (c..d).contains(&offset)));
                }
            }
        }
    }

    let domain = "sorted disjoint positive-width half-open byte ranges; offsets are relative to the unit base";
    use super::super::super::{Residency, dense::{self, Action}, units};
    let unit_cases = [
        ("fully_mapped", &[][..], &[(0, 4)][..], Some(Residency::Resident)),
        ("fully_unmapped", &[(0, 4)][..], &[(0, 4)][..], Some(Residency::NonResident)),
        ("within_range_cut", &[(0, 1)][..], &[(0, 4)][..], None),
        ("between_ranges_cut", &[(0, 1)][..], &[(0, 1), (3, 4)][..], None),
    ];
    for (class, spans, ranges, expected) in unit_cases {
        let identity = input(RESIDENCY_ROW, class, domain);
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || identity);
        assert_eq!(units::evaluate_state_of(&mut evaluation, spans, 0, ranges), expected);
        assert_eq!(units::state_of(spans, 0, ranges), expected);
    }

    let domain = "normalized old and new spans clipped to the same positive-width layer";
    let layer_cases = [
        ("same_spans", &[][..], &[][..], None),
        ("same_spans", &[(1, 2)][..], &[(1, 2)][..], None),
        ("same_spans", &[(0, 4)][..], &[(0, 4)][..], None),
        ("became_fully_unmapped", &[][..], &[(0, 4)][..], Some(Action::Zero)),
        ("became_fully_unmapped", &[(1, 2)][..], &[(0, 4)][..], Some(Action::Zero)),
        ("became_fully_mapped", &[(0, 4)][..], &[][..], Some(Action::Refill)),
        ("changed_partial_spans", &[(1, 2)][..], &[(2, 3)][..], Some(Action::Refill)),
        ("changed_partial_spans", &[(0, 4)][..], &[(2, 3)][..], Some(Action::Refill)),
        ("changed_partial_spans", &[][..], &[(2, 3)][..], Some(Action::Refill)),
    ];
    for (class, was, now, expected) in layer_cases {
        let identity = input(DENSE_ROW, class, domain);
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || identity);
        assert_eq!(dense::evaluate_layer_action(&mut evaluation, was, now, (0, 4)), expected);
        assert_eq!(dense::layer_action(was, now, (0, 4)), expected);
    }
    batch
}

#[test]
fn wifimg_fiximgc_map_domains() {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
    let keys = [BACKING_ROW, ALIAS_ROW, RESIDENCY_ROW, DENSE_ROW];
    let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
        .filter(|row| keys.contains(&row.key)).collect();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
        .filter(|entry| keys.contains(&entry.row)).collect();
    assert_eq!(rows.len(), 4);
    assert_eq!(entries.len(), 21);
    let batch = map_batches();
    let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &Proofs::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}
