use super::*;
use ash::vk::Handle;
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::WitnessBatch;

const PREMISE: &str = "Writer diagnostics and its native observed-row maps are enabled.";
const TEST: &str = "all_five_catalogues_use_one_audit";

fn rows_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [("image_fixture", "native_input")] || premises != PREMISE {
        return false;
    }
    let mut observed = Observed::default();
    let base = 0x10000;
    let other = 0x20000;
    observed.cells.insert((base, 0, 0), ObservedCell::default());
    observed.cells.insert((other, 0, 0), ObservedCell::default());
    let rows = observed.take_rows(base);
    if rows.cells.len() != 1 || observed.cells.len() != 1 || !observed.cells.contains_key(&(other, 0, 0)) {
        return false;
    }
    observed.restore_rows(rows);
    observed.cells.len() == 2
        && observed.cells.contains_key(&(base, 0, 0))
        && observed.cells.contains_key(&(other, 0, 0))
}

const NATIVE_PREMISE: &str = "A native park or restore was selected for one base.";
fn native_rows_proof(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != [("image_fixture", "native_input")] || premises != NATIVE_PREMISE { return false; }
    let mut ledger = Ledger::<NoDiag>::default();
    let base = 0x10000;
    let other = 0x20000;
    ledger.named.insert(base);
    ledger.recorded.insert((base, 0, 0));
    ledger.recorded.insert((other, 0, 0));
    let rows = ledger.park_rows(base);
    if !rows.named || rows.recorded != [(base, 0, 0)] || ledger.recorded.contains(&(base, 0, 0)) { return false; }
    ledger.put_rows(base, rows);
    ledger.named.contains(&base) && ledger.recorded.contains(&(base, 0, 0)) && ledger.recorded.contains(&(other, 0, 0))
}

pub(crate) const PROOFS: &[DomainProof<'static>] = &[
    DomainProof {
        row: PARK_OBSERVED_ROW, direction: Direction::PassesForAll, predicate: "image.ledger.park_observed",
        branch: "image.ledger.park_observed.moved", source: "image.ledger.move",
        premises: PREMISE, classes: &[("image_fixture", "native_input")],
        exclusion: "The native map extraction returns the rows within the inclusive base-key bounds for both maps, including the empty result.",
        test: TEST, executable: rows_proof, earlier_stop: None, stop_inputs: &[],
    },
    DomainProof {
        row: RESTORE_OBSERVED_ROW, direction: Direction::PassesForAll, predicate: "image.ledger.restore_observed",
        branch: "image.ledger.restore_observed.applied", source: "image.ledger.move",
        premises: PREMISE, classes: &[("image_fixture", "native_input")],
        exclusion: "Restoration extends both observed maps with already selected rows. Row contents and counts never select a refusal.",
        test: TEST, executable: rows_proof, earlier_stop: None, stop_inputs: &[],
    },
    DomainProof {
        row: PARK_ROW, direction: Direction::PassesForAll, predicate: "image.ledger.park",
        branch: "image.ledger.park.moved", source: "native ledger maps",
        premises: NATIVE_PREMISE, classes: &[("image_fixture", "native_input")],
        exclusion: "For the selected base, every map uses key bounds or the exact base key. It always transfers the selected rows, even when none exist.",
        test: TEST, executable: native_rows_proof, earlier_stop: None, stop_inputs: &[],
    },
    DomainProof {
        row: RESTORE_ROW, direction: Direction::PassesForAll, predicate: "image.ledger.restore",
        branch: "image.ledger.restore.applied", source: "native ledger maps",
        premises: NATIVE_PREMISE, classes: &[("image_fixture", "native_input")],
        exclusion: "The restoration inserts the supplied native rows, whether empty or nonempty, with no refusal arm.",
        test: TEST, executable: native_rows_proof, earlier_stop: None, stop_inputs: &[],
    },
];

pub(crate) fn ledger_batches() -> Vec<WitnessBatch> {
    let base = 0x10000;
    let other = 0x20000;
    let image = vk::Image::from_raw(1);
    let stale = vk::Image::from_raw(2);
    let mut visits = issue::allwhy::what_if::wifimg::Visits::default();
    visits.staging_fixture();

    let mut book = Observed::default();
    book.cells.insert((base, 0, 0), ObservedCell { image: Some(image), writers: BTreeSet::from([8]), ..Default::default() });
    book.cells.insert((base, 0, 1), ObservedCell { image: Some(stale), ..Default::default() });
    book.cells.insert((base, 0, 2), ObservedCell::default());
    book.cells.insert((other, 0, 0), ObservedCell::default());

    let empty = book.take_rows_with(0x30000, &mut visits);
    assert!(empty.cells.is_empty() && empty.carry.is_empty());
    book.restore_rows_with(empty, &mut visits);
    let mut parked = book.take_rows_with(base, &mut visits);
    assert_eq!(parked.cells.len(), 3);
    assert!(book.cells.contains_key(&(other, 0, 0)));
    parked.advance_with::<true>(3, base, image, Some(&mut visits));
    assert!(parked.cells.is_empty());
    assert_eq!(parked.carry.keys().copied().collect::<Vec<_>>(), [(base, 1, 0, 0)]);

    let layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: 56, width: 32, height: 32, levels: 1, slices: 4, linear_pitch: None,
    }).unwrap();
    let mut entry = alias::tests::entry(base, layout, 1, 4, Made::Texture);
    entry.image = image;
    let mut held = HashMap::new();
    held.insert(base, entry);
    book.restore_rows_with(parked, &mut visits);
    book.cells.insert((base, 0, 1), ObservedCell { image: Some(stale), ..Default::default() });
    book.cells.insert((base, 0, 2), ObservedCell { image: Some(image), writers: BTreeSet::from([9]), ..Default::default() });
    book.next_frame_with::<true>(&held, Some(&mut visits));
    assert_eq!(book.carry.keys().copied().collect::<Vec<_>>(), [(base, 1, 0, 0), (base, 1, 0, 2)]);
    let mut ledger = Ledger::<WithImageWhatIf<NoDiag>>::default();
    ledger.diagnostics.what_if(|v| v.staging_fixture());
    ledger.named.insert(base);
    ledger.recorded.insert((base, 0, 0));
    ledger.recorded.insert((other, 0, 0));
    let park = ledger.park_rows(base);
    assert_eq!(park.recorded, [(base, 0, 0)]);
    assert_eq!(ledger.recorded, BTreeSet::from([(other, 0, 0)]));
    ledger.put_rows(base, park);
    assert_eq!(ledger.recorded, BTreeSet::from([(base, 0, 0), (other, 0, 0)]));
    let empty = ledger.park_rows(0x30000);
    assert!(empty.recorded.is_empty());
    ledger.put_rows(0x30000, empty);
    let mut batches = ledger.diagnostics.what_if_visits().unwrap().take_image_batches();
    batches.push(visits.take_sealed());
    batches
}
