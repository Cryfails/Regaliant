use super::*;
use crate::seal_audit::{Direction, DomainProof};
use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};

const WIDTHS: &[(&str, &str)] = &[("dma-ledger", "dword"), ("dma-ledger", "qword")];
const RANGE_END: &str = "WAIT_REG_MEM requires a mapped eight-byte interval; the access width is four or eight";
const RANGE_WIDTH: &str = "WAIT_REG_MEM uses four bytes and WAIT_REG_MEM64 uses eight bytes";

pub(crate) fn domain_proofs() -> [DomainProof<'static>; 2] {
    [
        DomainProof {
            row: END, direction: Direction::PassesForAll,
            predicate: "wifcomp.dma.range.end", branch: "wifcomp.dma.range.end.fits",
            source: "Native checked half-open byte interval endpoint",
            premises: RANGE_END, classes: WIDTHS,
            exclusion: "mapping bounds address + 8 in u64; either access width is at most 8",
            test: "fixcompa_dma_ledger",
            executable: end_domain, earlier_stop: None, stop_inputs: &[],
        },
        DomainProof {
            row: NONEMPTY, direction: Direction::PassesForAll,
            predicate: "wifcomp.dma.range.nonempty", branch: "wifcomp.dma.range.nonempty.positive",
            source: "Native half-open byte interval has no bytes when empty",
            premises: RANGE_WIDTH, classes: WIDTHS,
            exclusion: "both decoded access widths are positive",
            test: "fixcompa_dma_ledger",
            executable: width_domain, earlier_stop: None, stop_inputs: &[],
        },
    ]
}

fn access_widths() -> [(&'static str, u64); 2] {
    [("dword", 4), ("qword", 8)]
}

fn width_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == WIDTHS && premises == RANGE_WIDTH && access_widths().into_iter().all(|(_, width)| {
        nonempty_with(width, &mut Evaluation::off())
    })
}

fn end_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != WIDTHS || premises != RANGE_END {
        return false;
    }
    let last = u64::MAX - 8;
    // The addition is monotone over the entire admitted address interval.
    // Check the largest possible mapped address at both widths.
    access_widths().into_iter().all(|(_, width)| {
        endpoint_with(last, width, &mut Evaluation::off()).is_some()
    }) && endpoint_with(last + 1, 8, &mut Evaluation::off()).is_none()
}

pub(crate) fn fixtures() -> (WitnessBatch, Vec<Input>) {
    let mut batch = WitnessBatch::default();
    let mut inputs = Vec::new();
    let mut input = |row: RowKey<'static>, class| {
        let input = Input {
            row,
            scenario: "dma-ledger",
            class,
            occurrence: Occurrence { command: inputs.len() as u64 + 1, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Exact { facts: row.prerequisite },
            device_offer: 0,
            specialization: "CP bounded interval ledger",
        };
        inputs.push(input.clone());
        input
    };

    // Booking refuses zero, wrapping or capacity-lost ranges. At capacity a
    // touching merge still fits. The next disjoint interval loses precision.
    let mut ledger = DmaRanges::default();
    let mut insert = |ledger: &mut DmaRanges, at, len, want, class| {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(INSERT, class));
        assert_eq!(ledger.insert_with(at, len, &mut evaluation), want);
    };
    insert(&mut ledger, 4, 0, Insert::Empty, "Empty");
    insert(&mut ledger, 4, 1, Insert::Disjoint, "Disjoint");
    for slot in 1..MAX_RANGES as u64 {
        assert_eq!(ledger.insert(4 + slot * 8, 1), Insert::Disjoint);
    }
    insert(&mut ledger, 5, 1, Insert::Merged, "Merged");
    insert(&mut ledger, 4 + MAX_RANGES as u64 * 8, 1, Insert::CapacityOverflow, "CapacityOverflow");
    insert(&mut ledger, 4, 1, Insert::AlreadyOverflowed, "AlreadyOverflowed");
    let mut wrapped = DmaRanges::default();
    insert(&mut wrapped, u64::MAX, 2, Insert::Wrapped, "Wrapped");
    assert!(wrapped.overflowed());

    let mut fresh = DmaRanges::default();
    for (ledger, want, class) in [(&fresh, true, "usable"), (&ledger, false, "lost")] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(OVERFLOW, class));
        assert_eq!(ledger.usable_with(&mut evaluation), want);
    }
    for (class, len) in access_widths() {
        for at in [0, u64::MAX - 8] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(END, class));
            assert_eq!(endpoint_with(at, len, &mut evaluation), Some(at + len));
        }
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(NONEMPTY, class));
        assert!(nonempty_with(len, &mut evaluation));
    }
    assert_eq!(fresh.coverage(4, 0), Coverage::Empty);
    assert_eq!(fresh.coverage(u64::MAX, 4), Coverage::Wrapped);
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COVERS, "no_history"));
        assert_eq!(fresh.overlap_with(4, 8, &mut evaluation), Coverage::Disjoint);
    }
    assert_eq!(fresh.insert(8, 8), Insert::Disjoint);
    // All nonempty half-open queries are inside, cross an edge, touch, or miss.
    for (at, end, want, class) in [
        (8, 12, Coverage::Overlap, "inside"), (4, 12, Coverage::Overlap, "crossing"),
        (12, 20, Coverage::Overlap, "crossing"), (4, 20, Coverage::Overlap, "crossing"),
        (4, 8, Coverage::Disjoint, "touching"), (16, 20, Coverage::Disjoint, "touching"),
        (0, 4, Coverage::Disjoint, "away"), (20, 24, Coverage::Disjoint, "away"),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COVERS, class));
        assert_eq!(fresh.overlap_with(at, end, &mut evaluation), want);
        assert_eq!(fresh.coverage(at, end - at), want);
    }
    (batch, inputs)
}
