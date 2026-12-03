//! G4. Arena identity, allocation ranges and the renderer's frame wait.

use std::{cell::Cell, collections::BTreeMap};

use super::order::{Accepted, AcceptedCopy};
use super::{Count, HookArgs, Probe, Read, Report, Row, TapResult, fingerprint, probe};

const HANDLE: u64 = 0x2f643f0;
const ARENA: u64 = 0x2f65470;
const FLIP_AT: u64 = 0x904090;
const RESET_AT: u64 = 0x811860;
const RESET_RETURN: u64 = 0x811c3d;
const ALLOC_AT: u64 = 0x7f9cf0;
const ALLOC_RETURN: u64 = 0x7f9f4c;
const EOP_AT: u64 = 0x1d18830;
const WAIT_AT: u64 = 0x9040f1;
const WAIT_RETURN: u64 = 0x904126;
const WAIT_PATH: &[super::Fingerprint] = &[fingerprint(0x9040ec, 0x41, 0xf48f4973163a113d)];

pub(super) const FLIP: Probe = probe(
    FLIP_AT,
    6,
    0x82d75a35aabe38aa,
    &[
        fingerprint(0xa1518b, 5, 0xf84855b8684efbed),
        fingerprint(FLIP_AT, 0x1d, 0x0e5dc1eea3f02b1a),
    ],
    flip,
);
pub(super) const RESET_ENTRY: Probe = probe(RESET_AT, 5, 0x0c3a1f7669bc43c3, &[], reset_entry);
pub(super) const RESET_DONE: Probe = probe(
    RESET_RETURN,
    7,
    0x15df431e17655805,
    &[fingerprint(0x811c27, 0x25, 0x31b4fbe2213a0ab6)],
    reset_done,
);
pub(super) const ALLOC_ENTRY: Probe = probe(
    ALLOC_AT,
    6,
    0x82d75a35aabe38aa,
    &[fingerprint(0x7f9cf0, 0x1b, 0xbb9949b46d2c94a7)],
    alloc_entry,
);
pub(super) const ALLOC_DONE: Probe = probe(
    ALLOC_RETURN,
    5,
    0xf09bb2dab950a421,
    &[fingerprint(0x7f9f02, 0x59, 0xe491a67bebb7c472)],
    alloc_done,
);
pub(super) const EOP: Probe = probe(
    EOP_AT,
    6,
    0x82d75a35aabe38aa,
    &[fingerprint(0x904030, 76, 0x03fea51cf0cb699d)],
    eop,
);
pub(super) const WAIT_START: Probe = probe(WAIT_AT, 7, 0x99b82a6b04e5f96a, WAIT_PATH, wait);
pub(super) const WAIT_DONE: Probe = probe(WAIT_RETURN, 7, 0xd93ad27ef85777f6, WAIT_PATH, wait);

#[derive(Clone, Copy)]
struct Stamp {
    epoch: u64,
    frame: u64,
    generation: u64,
    value: u64,
}

thread_local! {
    static RESET: Cell<Option<Stamp>> = const { Cell::new(None) };
    static ALLOCATION: Cell<Option<Stamp>> = const { Cell::new(None) };
    static HANDLE_EPOCH: Cell<u64> = const { Cell::new(0) };
}

fn flip(args: &HookArgs<'_>, read: &Read) -> TapResult {
    if read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())? != 0xa15190 {
        return Ok(None);
    }
    let renderer = args.gpr(7);
    let generation = u64::from(read.d(renderer, 0xc).ok_or(())?);
    let handle_read = HANDLE_EPOCH.get() != args.epoch;
    let (index, pointer) = if handle_read {
        let address = crate::jobidle::image_base().checked_add(HANDLE).ok_or(())?;
        let bytes = read.bytes::<12>(address, 8).ok_or(())?;
        HANDLE_EPOCH.set(args.epoch);
        (
            u32::from_le_bytes(bytes[8..].try_into().unwrap()),
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        )
    } else {
        (0, 0)
    };
    Ok(Some((
        u64::from(handle_read),
        [
            renderer,
            generation,
            u64::from(index),
            pointer,
            args.gpr(5),
            0,
            0,
            0,
        ],
    )))
}

fn matches_object(pointer: u64, rva: u64) -> bool {
    pointer.checked_sub(crate::jobidle::image_base()) == Some(rva)
}

fn reset_entry(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let object = args.gpr(7);
    if !matches_object(object, ARENA) {
        return Ok(None);
    }
    let frame = args
        .entry_rsp()
        .and_then(|sp| sp.checked_sub(8))
        .ok_or(())?;
    let generation = read.generation().ok_or(())?;
    let value = u64::from(read.d(object, 0x90).ok_or(())?);
    RESET.set(Some(Stamp {
        epoch: args.epoch,
        frame,
        generation,
        value,
    }));
    Ok(Some((0, [object, generation, value, frame, 0, 0, 0, 0])))
}

fn reset_done(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let object = args.gpr(3);
    if !matches_object(object, ARENA) {
        return Ok(None);
    }
    let stamp = RESET
        .take()
        .filter(|stamp| stamp.epoch == args.epoch && stamp.frame == args.gpr(5))
        .ok_or(())?;
    let generation = read.generation().ok_or(())?;
    let slot = u64::from(read.d(object, 0x90).ok_or(())?);
    Ok(Some((
        0,
        [
            object,
            stamp.generation,
            stamp.value,
            generation,
            slot,
            stamp.frame,
            0,
            0,
        ],
    )))
}

fn alloc_entry(args: &HookArgs<'_>, read: &Read) -> TapResult {
    if !matches_object(args.gpr(6), HANDLE) {
        return Ok(None);
    }
    let frame = args
        .entry_rsp()
        .and_then(|sp| sp.checked_sub(8))
        .ok_or(())?;
    let generation = read.generation().ok_or(())?;
    let value = args.gpr(7);
    ALLOCATION.set(Some(Stamp {
        epoch: args.epoch,
        frame,
        generation,
        value,
    }));
    // The return receipt carries the frame and size. This bounded TLS stamp
    // avoids spending a journal row on every allocator invocation.
    super::stamp_only()
}

fn alloc_done(args: &HookArgs<'_>, read: &Read) -> TapResult {
    if !matches_object(args.gpr(12), HANDLE) {
        return Ok(None);
    }
    let stamp = ALLOCATION
        .take()
        .filter(|stamp| stamp.epoch == args.epoch && stamp.frame == args.gpr(5))
        .ok_or(())?;
    let size = args.gpr(3);
    let generation = read.generation().ok_or(())?;
    let caller = read.return_rva(stamp.frame, 8).ok_or(())?;
    let pointer = args.gpr(0);
    let valid = pointer != 0
        && size != 0
        && size == stamp.value
        && stamp.generation == generation
        && pointer.checked_add(size).is_some();
    Ok(Some((
        u64::from(!valid),
        [
            pointer,
            size,
            caller,
            generation,
            stamp.generation,
            stamp.frame,
            0,
            0,
        ],
    )))
}

fn wait(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let renderer = args.gpr(3);
    let generation = u64::from(read.d(renderer, 0xc).ok_or(())?);
    let parity = u64::from(read.d(renderer, 0x918).ok_or(())?);
    if parity > 1 {
        return Err(());
    }
    let label = read.q(renderer, 0x8e8 + 8 * parity).ok_or(())?;
    let expected = read.q(renderer, 0x8f8 + 8 * parity).ok_or(())?;
    // At WAIT_RETURN either branch has already observed the equality.
    Ok(Some((
        0,
        [
            renderer,
            generation,
            parity,
            label,
            expected,
            args.gpr(5),
            0,
            0,
        ],
    )))
}

fn eop(args: &HookArgs<'_>, read: &Read) -> TapResult {
    if read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())? != 0x904071 {
        return Ok(None);
    }
    let cb = args.gpr(7);
    Ok(Some((
        0,
        [
            cb,
            args.gpr(8),
            u64::from(args.gpr(9) as u32),
            read.cursor(cb).ok_or(())?,
            args.gpr(5),
            super::super::super::order::generation(args.epoch, cb).map_or(0, |v| v.0),
            super::super::super::span::producer().unwrap_or(0),
            0,
        ],
    )))
}

#[derive(Default)]
struct RangeIndex {
    ranges: Vec<(u64, u64)>,
    // Prefix maximum at each sorted start makes the overlap query logarithmic.
    max_end: Vec<u64>,
}

impl RangeIndex {
    fn finish(&mut self) {
        self.ranges.sort_unstable();
        let mut max_end = 0;
        self.max_end = self
            .ranges
            .iter()
            .map(|&(_, end)| {
                max_end = end.max(max_end);
                max_end
            })
            .collect();
    }

    fn overlaps(&self, start: u64, end: u64) -> bool {
        let count = self.ranges.partition_point(|&(other, _)| other < end);
        count
            .checked_sub(1)
            .is_some_and(|i| self.max_end[i] > start)
    }

    fn covers(&self, start: u64, end: u64) -> bool {
        let count = self.ranges.partition_point(|&(other, _)| other <= start);
        count.checked_sub(1).is_some_and(|i| self.max_end[i] >= end)
    }
}

fn bad_slot(before: u64, after: u64) -> bool {
    before > 1 || after != (before ^ 1)
}

fn generation_differs(prior: Row, next: Row) -> bool {
    let [_, before_generation, before, after_generation, ..] = next.words;
    before_generation != after_generation
        || (prior.words[3] as u32).wrapping_add(1) != after_generation as u32
        || prior.words[4] != before
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct Label {
    pub(in crate::gpu::native_pass) key: Accepted,
    pub(in crate::gpu::native_pass) frame: u32,
    pub(in crate::gpu::native_pass) address: u64,
    pub(in crate::gpu::native_pass) observed_tick: Option<u64>,
}

pub(in crate::gpu::native_pass) struct Receipts<'a> {
    pub(in crate::gpu::native_pass) copies: &'a [AcceptedCopy],
    pub(in crate::gpu::native_pass) labels: &'a [Label],
    // A separate signal and wait can prove an otherwise late copy's edge.
    pub(in crate::gpu::native_pass) proved_copy_edges: &'a [(Accepted, Accepted)],
}

fn copy_after_label(
    copy: Accepted,
    label: Accepted,
    proved_edges: &[(Accepted, Accepted)],
) -> Option<bool> {
    if proved_edges.contains(&(copy, label)) {
        return Some(false);
    }
    match (copy.earlier(label), label.earlier(copy)) {
        (Some(true), _) => Some(false),
        (_, Some(true)) => Some(true),
        _ => None,
    }
}

pub(super) fn summarize(report: &mut Report<'_>, rows: &[Row], receipts: Option<Receipts<'_>>) {
    let mut ranges = BTreeMap::<u32, RangeIndex>::new();
    let mut resets = BTreeMap::<u32, Vec<Row>>::new();
    let mut reset_entries = BTreeMap::<u32, u64>::new();
    let mut labels = BTreeMap::<u32, Option<u64>>::new();
    for &row in rows {
        match row.site {
            ALLOC_RETURN if row.kind == 0 => {
                let [pointer, size, _, generation, ..] = row.words;
                ranges
                    .entry(generation as u32)
                    .or_default()
                    .ranges
                    .push((pointer, pointer + size));
            }
            RESET_RETURN => resets.entry(row.words[3] as u32).or_default().push(row),
            RESET_AT => *reset_entries.entry(row.words[1] as u32).or_default() += 1,
            EOP_AT => {
                labels
                    .entry(row.words[2] as u32)
                    .and_modify(|address| *address = None)
                    .or_insert(Some(row.words[1]));
            }
            _ => {}
        }
    }
    ranges.values_mut().for_each(RangeIndex::finish);
    let (
        mut handle_index,
        mut handle_pointer,
        mut reset_count,
        mut slots,
        mut gen_step,
        mut bad_alloc,
        mut next_overlap,
        mut labels_seen,
    ) = (
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
    );
    let mut flips = 0;
    let mut c2_candidates = 0;
    let mut prior_resets = BTreeMap::<u64, Row>::new();
    let mut wait_gap = Count::default();
    for &row in rows {
        if row.site == RESET_RETURN {
            let prior = prior_resets.insert(row.words[0], row);
            if report.scored(row)
                && let Some(prior) = prior
            {
                gen_step.observe(generation_differs(prior, row), row);
            }
        }
        // The handle can be sampled in the left guard before the scored flips.
        if row.site == FLIP_AT && row.kind == 1 && handle_index.population == 0 {
            handle_index.observe(row.words[2] < 2, row);
            handle_pointer.observe(row.words[3] != 0, row);
        }
        if !report.scored(row) {
            continue;
        }
        match row.site {
            FLIP_AT => {
                flips += 1;
                let generation = (row.words[1] as u32).wrapping_add(1);
                let paired = resets.get(&generation).map_or(0, Vec::len);
                reset_count.observe(
                    reset_entries.get(&generation) != Some(&1) || paired != 1,
                    row,
                );
            }
            RESET_RETURN => {
                let [_, _, before, _, after, ..] = row.words;
                slots.observe(bad_slot(before, after), row);
            }
            ALLOC_RETURN => {
                bad_alloc.observe(row.kind != 0, row);
                if row.kind != 0 {
                    continue;
                }
                let [ptr, size, _, generation, ..] = row.words;
                let frame = generation as u32;
                if let Some(previous) = ranges.get(&frame.wrapping_sub(1)) {
                    next_overlap.observe(previous.overlaps(ptr, ptr + size), row);
                }
                if ranges.contains_key(&frame.wrapping_sub(2)) {
                    c2_candidates += 1;
                }
            }
            WAIT_RETURN => {
                let frame = (row.words[1] as u32).wrapping_sub(2);
                let label = labels.get(&frame).copied().flatten();
                wait_gap.observe(label.is_none(), row);
                if let Some(label) = label {
                    labels_seen.observe(
                        label != row.words[3] || u64::from(frame) != row.words[4],
                        row,
                    );
                }
            }
            _ => {}
        }
    }
    report.require(&[FLIP_AT]);
    handle_index.print(
        report,
        "G4",
        "handle_index_below_two",
        "first_renderer_flip",
    );
    handle_pointer.print(
        report,
        "G4",
        "handle_pointer_nonzero",
        "first_renderer_flip",
    );
    report.require(&[FLIP_AT, RESET_AT, RESET_RETURN]);
    reset_count.print(report, "G4", "reset_count_differs", "renderer_frames");
    slots.print(
        report,
        "G4",
        "slot_alternation_differs",
        "reset_entry_and_store",
    );
    gen_step.print(report, "G4", "generation_step_differs", "successive_resets");
    report.require(&[ALLOC_AT, ALLOC_RETURN]);
    bad_alloc.print(report, "G4", "allocation_unreadable", "allocator_returns");
    next_overlap.print(report, "G4", "overlap_c_plus_1", "arena_allocation_ranges");
    report.require(&[EOP_AT, WAIT_RETURN]);
    labels_seen.print(report, "G4", "label_wait_differs", "eop_and_renderer_wait");
    wait_gap.print(report, "G4", "label_wait_unjoined", "eop_and_renderer_wait");
    report.gap(
        "G4",
        "outstanding_arena_jobs",
        flips,
        "arena_job_lifecycle_census_unproved",
    );
    let Some(receipts) = receipts else {
        report.gap(
            "G4",
            "overlap_c_plus_2_before_label",
            c2_candidates,
            "accepted_arena_label_order_incomplete",
        );
        let copies = rows
            .iter()
            .filter(|r| [0x9131c0, 0x914e10, 0x912e60].contains(&r.site) && report.scored(**r))
            .count() as u64;
        report.gap(
            "G4",
            "arena_copies_after_label",
            copies,
            "accepted_arena_label_order_incomplete",
        );
        return;
    };
    let mut more_overlap = Count::default();
    let mut label_unjoined = Count::default();
    let mut accepted_labels = BTreeMap::<u32, Option<Label>>::new();
    for &label in receipts.labels {
        if labels.get(&label.frame).copied().flatten() == Some(label.address) {
            accepted_labels
                .entry(label.frame)
                .and_modify(|entry| *entry = None)
                .or_insert(Some(label));
        }
    }
    for &row in rows {
        if row.site != ALLOC_RETURN || row.kind != 0 || !report.scored(row) {
            continue;
        }
        let [ptr, size, _, generation, ..] = row.words;
        let c = (generation as u32).wrapping_sub(2);
        let Some(prior) = ranges.get(&c) else {
            continue;
        };
        match accepted_labels
            .get(&c)
            .copied()
            .flatten()
            .and_then(|label| label.observed_tick)
        {
            Some(tick) if row.end < tick => {
                label_unjoined.observe(false, row);
                more_overlap.observe(prior.overlaps(ptr, ptr + size), row);
            }
            Some(tick) if row.start >= tick => label_unjoined.observe(false, row),
            _ => label_unjoined.observe(true, row),
        }
    }
    let (mut late_copy, mut unjoined) = (0, 0);
    let mut eligible = 0;
    for copy in receipts.copies {
        let Some(end) = copy
            .source
            .checked_add(copy.bytes)
            .filter(|_| copy.bytes != 0)
        else {
            continue;
        };
        if !ranges
            .get(&copy.frame)
            .is_some_and(|arena| arena.covers(copy.source, end))
        {
            continue;
        }
        let label = accepted_labels.get(&copy.frame).copied().flatten();
        if let Some(late) = label
            .and_then(|label| copy_after_label(copy.key, label.key, receipts.proved_copy_edges))
        {
            eligible += 1;
            late_copy += u64::from(late);
        } else {
            unjoined += 1;
        }
    }
    report.require(&[EOP_AT, ALLOC_AT, ALLOC_RETURN, WAIT_AT, WAIT_RETURN]);
    more_overlap.print(
        report,
        "G4",
        "overlap_c_plus_2_before_label",
        "accepted_label_completion",
    );
    label_unjoined.print(
        report,
        "G4",
        "c_plus_2_label_unjoined",
        "accepted_label_completion",
    );
    report.count(
        "G4",
        "arena_copies_after_label",
        late_copy,
        eligible,
        "accepted_order",
    );
    report.count(
        "G4",
        "arena_copy_label_unjoined",
        unjoined,
        eligible + unjoined,
        "accepted_order",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_jump_fails_and_wrap_is_contiguous() {
        let reset = |generation: u32, before, after| Row {
            site: RESET_RETURN,
            start: 0,
            end: 0,
            thread: 1,
            kind: 0,
            words: [
                0,
                u64::from(generation),
                before,
                u64::from(generation),
                after,
                0,
                0,
                0,
            ],
        };
        assert!(generation_differs(reset(3, 0, 1), reset(5, 1, 0)));
        assert!(!generation_differs(reset(3, 0, 1), reset(4, 1, 0)));
        assert!(!generation_differs(reset(u32::MAX, 0, 1), reset(0, 1, 0)));
    }

    #[test]
    fn rejects_slot_reuse_and_detects_nested_live_ranges() {
        assert!(!bad_slot(0, 1));
        assert!(!bad_slot(1, 0));
        assert!(bad_slot(1, 1));
        assert!(bad_slot(5, 4));
        let mut ranges = RangeIndex {
            ranges: vec![(64, 96), (16, 80), (32, 35)],
            ..RangeIndex::default()
        };
        ranges.finish();
        assert!(ranges.overlaps(38, 50));
        assert!(!ranges.overlaps(96, 100));
        assert!(ranges.covers(70, 96));
        assert!(!ranges.covers(50, 85));
    }
}
