use super::*;
use crate::seal_audit::{AuditMode, Direction, DomainProof, Proofs, catalogues, verify};
use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};

const WHOLE_PREMISE: &str = "The native extent is Marks::Whole, which carries no subresource set.";
const CELLS_PREMISE: &str = "A nonempty native Marks::Cells set and a held surface at the same base.";
const TEST: &str = "wifimg_fiximgc_alias_domains";
const WHOLE_SOURCE: &str = "Vulkan Memory Aliasing; native ledger";
const CELLS_SOURCE: &str = "native alias_holes and active surfaces";

fn prove_whole(classes: &[(&str, &str)], premise: &str) -> bool {
    if classes != [("alias_domain", "whole_mark")] || premise != WHOLE_PREMISE {
        return false;
    }
    take_alias_extent(&mut Evaluation::<Off>::off(), &Marks::Whole).is_none()
}

fn held_entry() -> Entry {
    let layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: 56, width: 32, height: 32, levels: 1, slices: 4, linear_pitch: None,
    }).unwrap();
    tests::entry(0x10000, layout, 1, 4, Made::Texture)
}

fn prove_cells(classes: &[(&str, &str)], premise: &str) -> bool {
    if classes != [("alias_domain", "held_with_cells")] || premise != CELLS_PREMISE {
        return false;
    }
    let mut entry = held_entry();
    let input = BTreeSet::from([(0, 0), (0, 3)]);
    take_alias_cells(&mut Evaluation::<Off>::off(), input.clone(), || Some(&mut entry))
        .is_some_and(|(held, cells)| held.made == Made::Texture && cells == input)
}

pub(crate) const PROOFS: &[DomainProof<'static>] = &[
    DomainProof {
        row: ALIAS_WHOLE_ROW, direction: Direction::PassesForAll,
        predicate: "image.alias.whole", branch: "image.alias.whole.selected", source: WHOLE_SOURCE,
        premises: WHOLE_PREMISE, classes: &[("alias_domain", "whole_mark")],
        exclusion: "Marks has two variants. A whole mark contains no cells, so the only legal result is the whole-alias fallback.",
        test: TEST, executable: prove_whole, earlier_stop: None, stop_inputs: &[],
    },
    DomainProof {
        row: ALIAS_CELLS_ROW, direction: Direction::PassesForAll,
        predicate: "image.alias.cells", branch: "image.alias.cells.applied", source: CELLS_SOURCE,
        premises: CELLS_PREMISE, classes: &[("alias_domain", "held_with_cells")],
        exclusion: "The only guards are an empty set and an unsuccessful surface lookup. The premises exclude both, independent of cell identities.",
        test: TEST, executable: prove_cells, earlier_stop: None, stop_inputs: &[],
    },
];

pub(crate) fn alias_batch() -> (WitnessBatch, WitnessBatch) {
    let mut batch = WitnessBatch::default();
    let mut ordinal = 0;
    let mut input = |row, class, provenance| {
        ordinal += 1;
        Input { row, class, scenario: "alias_domain", run: Run::Fixture, provenance,
            occurrence: Occurrence { command: ordinal, version: ordinal, generation: 0 },
            device_offer: 0, specialization: "native alias invalidation" }
    };
    let mut check_resident = |runs: &[(u32, u32)], layer, expected| {
        let identity = input(ALIAS_RESIDENT_ROW, "resident_membership", Provenance::Varied {
            domain: "layer membership in sorted disjoint retained device-value runs",
            representative: "below, at, within and above run boundaries", preserved: "half-open allocated layers",
        });
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || identity);
        assert_eq!(take_alias_resident(&mut evaluation, runs, layer), expected);
        assert_eq!(take_alias_resident(&mut Evaluation::<Off>::off(), runs, layer), expected);
    };
    for layer in [0, 1, 2, 3, 4, 5, 6, u32::MAX - 1, u32::MAX] {
        check_resident(&[(1, 3), (4, 6), (u32::MAX - 1, u32::MAX)], layer,
            !matches!(layer, 1 | 2 | 4 | 5) && layer != u32::MAX - 1);
    }

    let whole = input(ALIAS_WHOLE_ROW, "whole_mark", Provenance::Premise {
        missing: WHOLE_PREMISE, preserved: "native mark-extent variant",
    });
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || whole.clone());
        assert!(take_alias_extent(&mut evaluation, &Marks::Whole).is_none());
    }
    let prior = batch.events().count();
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || whole);
        assert!(take_alias_extent(&mut evaluation, &Marks::Cells(BTreeSet::from([(0, 0)]))).is_some());
    }
    assert_eq!(batch.events().count(), prior);
    let cells = input(ALIAS_CELLS_ROW, "held_with_cells", Provenance::Premise {
        missing: CELLS_PREMISE, preserved: "native cell set and active-surface lookup",
    });
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || cells.clone());
        let mut e = held_entry();
        let mark = BTreeSet::from([(0, 2)]);
        let (target, selected) = take_alias_cells(&mut evaluation, mark.clone(), || Some(&mut e)).unwrap();
        target.alias_holes.cells.extend(selected);
        assert_eq!(e.alias_holes.cells, mark);
    }
    let prior = batch.events().count();
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || cells.clone());
        assert!(take_alias_cells(&mut evaluation, BTreeSet::new(), || panic!("empty mark looked up a surface")).is_none());
    }
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || cells);
        assert!(take_alias_cells(&mut evaluation, BTreeSet::from([(0, 0)]), || None).is_none());
    }
    assert_eq!(batch.events().count(), prior);
    let mut images = NativeImages::<WithImageWhatIf<ImageDiagnosticsOn>>::with_diagnostics();
    images.contents.ledger.diagnostics.what_if(|v| v.staging_fixture());
    let base = 0x10000;
    // Made is Texture, Color or Depth. Only a non-texture without the exact
    // pending reason appends it. Exercise both ways of invalidating an alias.
    for whole in [false, true] {
        for made in [Made::Texture, Made::Color, Made::Depth] {
            for existing in [false, true] {
                let mut entry = held_entry();
                entry.made = made;
                entry.pending.push("different_reason".into());
                if existing {
                    entry.pending.push(hole::IMAGE_CONTENTS_UNPROVEN.into());
                }
                images.surf_insert(base, entry);
                let marks = if whole { Marks::Whole } else { Marks::Cells([(0, 0)].into()) };
                images.apply_marks(base, marks);
                let held = &images.active.surfaces[&base];
                assert_eq!(held.pending[0], "different_reason");
                assert_eq!(
                    held.pending.iter().filter(|n| *n == hole::IMAGE_CONTENTS_UNPROVEN).count(),
                    usize::from(existing || made != Made::Texture),
                );
                images.active.surfaces.remove(&base);
            }
        }
    }
    let mut entry = held_entry();
    entry.made = Made::Color;
    images.surf_insert(base, entry);
    images.apply_marks(base, Marks::Cells(BTreeSet::new()));
    images.apply_marks(base + 1, Marks::Whole);
    assert!(images.active.surfaces[&base].pending.is_empty());
    images.active.surfaces.clear();
    let aliases = images.contents.ledger.diagnostics.what_if_visits().unwrap().take_sealed();
    assert_eq!(aliases.events().filter(|(_, _, input)| input.row == ALIAS_PENDING_ROW).count(), 12);
    (batch, aliases)
}

#[test]
fn wifimg_fiximgc_alias_domains() {
    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
    let keys = [ALIAS_RESIDENT_ROW, ALIAS_WHOLE_ROW, ALIAS_CELLS_ROW, ALIAS_PENDING_ROW];
    let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter().filter(|row| keys.contains(&row.key)).collect();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter().filter(|entry| keys.contains(&entry.row)).collect();
    assert_eq!(rows.len(), keys.len());
    assert_eq!(entries.len(), 7);
    let (batch, pending) = alias_batch();
    let proofs = Proofs { domains: PROOFS, ..Proofs::default() };
    let audit = verify(rows, &entries, [&batch, &pending], AuditMode::UNIT, &proofs).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}
