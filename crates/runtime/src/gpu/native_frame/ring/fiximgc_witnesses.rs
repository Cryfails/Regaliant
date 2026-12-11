use super::*;
use rdna::seal::WitnessBatch;

fn packet(count: u32, capacity: u32, overflow: u32, entries: &[(u32, u32)]) -> Vec<u8> {
    let mut bytes = vec![0; HEADER_BYTES + entries.len() * ENTRY_BYTES];
    bytes[..4].copy_from_slice(&count.to_le_bytes());
    bytes[4..8].copy_from_slice(&capacity.to_le_bytes());
    bytes[8..12].copy_from_slice(&overflow.to_le_bytes());
    for (&(kind, code), slot) in entries.iter().zip(bytes[HEADER_BYTES..].chunks_exact_mut(ENTRY_BYTES)) {
        slot[4..8].copy_from_slice(&code.to_le_bytes());
        slot[20..24].copy_from_slice(&kind.to_le_bytes());
    }
    bytes
}

pub(crate) fn ring_batch() -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    let mut read = |bytes: &[u8], notes: &[TableNote]| {
        let holes = read_holes_with::<DiagnosticTableKey, On, false>(
            bytes, notes, &mut RingEvidence { batch: &mut batch, run: Run::Fixture, fence: 1 },
            |_, _, _| {},
        );
        assert_eq!(holes, read_holes::<DiagnosticTableKey>(bytes, notes));
        holes
    };
    // HEADER_BYTES is independent of both count and advertised capacity.
    for length in 0..HEADER_BYTES {
        assert!(read(&vec![0; length], &[]).is_empty());
    }
    assert!(read(&packet(0, 0, 0, &[]), &[]).is_empty());
    for (count, capacity, slots, overflow, fits) in [
        (0, 0, 0, 0, true),
        (0, 1, 1, 0, true),
        (1, 1, 1, 0, true),
        (2, 1, 2, 0, false),
        (2, 2, 1, 0, false),
        (1, 1, 1, 2, false),
        (u32::MAX, u32::MAX, 0, 0, false),
    ] {
        let entries = vec![(KIND_USE, u32::MAX); slots];
        let holes = read(&packet(count, capacity, overflow, &entries), &[]);
        assert_eq!(holes.first().map(|hole| hole.name.as_str()), (!fits).then_some(RING_OVERFLOW));
    }
    for (kind, code, name) in [
        (KIND_USE, 0, None),
        (KIND_USE, CODE_DESC_GPU_UNMAPPED, None),
        (KIND_USE, u32::MAX, None),
        (KIND_HOLE, CODE_DESC_GPU_UNMAPPED, Some("desc_gpu_unmapped")),
        (KIND_HOLE, CODE_IMAGE_TABLE_ENTRY_MASK, None),
        (KIND_HOLE, 0, Some(RING_CODE_UNKNOWN)),
        (KIND_HOLE, u32::MAX, Some(RING_CODE_UNKNOWN)),
        (2, CODE_DESC_GPU_UNMAPPED, Some(RING_CODE_UNKNOWN)),
        (u32::MAX, CODE_IMAGE_TABLE_ENTRY_MASK, Some(RING_CODE_UNKNOWN)),
    ] {
        let holes = read(&packet(1, 1, 0, &[(kind, code)]), &[]);
        assert_eq!(holes.first().map(|hole| hole.name.as_str()), name);
    }
    let at = |queue, seq| At { queue, seq, packet: 0, submit: 5 };
    let mut bytes = packet(3, 3, 0, &[(KIND_HOLE, CODE_IMAGE_TABLE_ENTRY); 3]);
    set_slot(&mut bytes, 0, 4, 2, 0, 61);
    set_slot(&mut bytes, 1, 4, 2, 0, 61);
    set_slot(&mut bytes, 2, 4, 3, 0, 61);
    for (count, expected) in [(0, "beyond_entries"), (61, "beyond_entries"), (62, "unnoted"), (u32::MAX, "unnoted")] {
        let notes = [
            TableNote { at: at(3, 5), entries: count, failed: vec![] },
            TableNote { at: at(2, 4), entries: count, failed: vec![] },
        ];
        let holes = read(&bytes, &notes);
        assert_eq!(holes.len(), 2);
        assert_eq!(holes[0].name, format!("image_table_entry:{expected}"));
        assert_eq!(holes[0].at.unwrap().queue, 2);
        assert_eq!(holes[1].name, "image_table_entry:unnoted");
        assert_eq!(holes[1].at.unwrap().queue, 3);
    }

    for index in 0..64u32 {
        let entries = [(KIND_HOLE, CODE_IMAGE_TABLE_ENTRY_MASK), (KIND_HOLE, CODE_IMAGE_TABLE_ENTRY)];
        let mut bytes = packet(2, 2, 0, &entries);
        set_slot(&mut bytes, 0, 4, 2, 0, 1 << index);
        set_slot(&mut bytes, 1, 4, 2, 0, u64::from(index));
        let notes = [TableNote { at: at(2, 4), entries: 64, failed: vec![(index, "fixture".into(), 0x100)] }];
        let holes = read(&bytes, &notes);
        assert_eq!(holes.len(), 1);
        assert_eq!(holes[0].name, "image_table_entry:fixture");
        assert_eq!(holes[0].addr, 0x100);
    }
    let mut bytes = packet(2, 2, 0, &[(KIND_HOLE, CODE_IMAGE_TABLE_ENTRY_MASK); 2]);
    set_slot(&mut bytes, 0, 4, 2, 0, 0);
    set_slot(&mut bytes, 1, 4, 2, 0, u64::MAX);
    assert_eq!(read(&bytes, &[]).len(), 64);

    let mut bytes = packet(3, 3, 0, &[(KIND_HOLE, CODE_GLOBAL_OUT_OF_EXTENT); 3]);
    set_slot(&mut bytes, 0, 4, 2, 0x500, 11);
    set_slot(&mut bytes, 1, 4, 2, 0x100, 11);
    set_slot(&mut bytes, 2, 4, 2, 0x300, 12);
    let holes = read(&bytes, &[]);
    assert_eq!(holes.iter().map(|h| h.addr).collect::<Vec<_>>(), [0x100, 0x300]);
    batch
}

fn set_slot(bytes: &mut [u8], slot: usize, seq: u32, queue: u32, addr: u64, extra: u64) {
    let o = HEADER_BYTES + slot * ENTRY_BYTES;
    bytes[o..o + 4].copy_from_slice(&seq.to_le_bytes());
    bytes[o + 8..o + 16].copy_from_slice(&addr.to_le_bytes());
    bytes[o + 16..o + 20].copy_from_slice(&queue.to_le_bytes());
    bytes[o + 24..o + 32].copy_from_slice(&extra.to_le_bytes());
}

#[test]
fn wifimg_fiximgc_ring_domains() {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
    let keys = [HEADER_ROW, FITS_ROW, KIND_ROW, TABLE_NOTE_ROW, TABLE_FORM_ROW, FOLD_ROW];
    let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
        .filter(|row| keys.contains(&row.key)).collect();
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
        .filter(|entry| keys.contains(&entry.row)).collect();
    assert_eq!(rows.len(), keys.len());
    assert_eq!(entries.len(), 17);
    let batch = ring_batch();
    let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &Proofs::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}
