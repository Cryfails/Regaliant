//! Rule tests of the command processor's waits and of the memory packets' address checks (part cp2 of the owner's list): the WAIT_REG_MEM compare
//! functions with a value below, equal to and above the reference, under a mask, 32 and 64-bit; WRITE_DATA and RELEASE_MEM at an address the host
//! does not map. The Spine side of the same waits (a counter past the reference, the wide wait against a 4-byte writer) and the WRITE_DATA label
//! forms booked in the Spine are in `submit/wide_wait_tests.rs`.
//!
//! No new rule: each case pins what the reader does today against its primary source, with a case where the rule must change nothing. Cost: none
//! in the frame path (test code only).
//!
//! Primary text (PAL `gfx9_plus_merged_f32_pfp_pm4_packets.h`): `PFP_WAIT_REG_MEM_function_enum` (0 always_pass, 1 less_than_ref_value, 2
//! less_than_equal_to_the_ref_value, 3 equal_to_the_reference_value, 4 not_equal_reference_value, 5 greater_than_or_equal_reference_value, 6
//! greater_than_reference_value; 7 is not defined), `PM4_PFP_WAIT_REG_MEM` (ordinal2 function bits 2:0, mem_space bits 5:4; then the address, the
//! reference, the mask, the poll interval) and `PM4_PFP_WAIT_REG_MEM64` (the reference and the mask are 64-bit, two dwords each).

use super::*;

/// WAIT_REG_MEM against memory (mem_space 1): `func` in bits 2:0.
fn wait32(func: u32, addr: u64, reference: u32, mask: u32) -> Vec<u32> {
    pkt(op::WAIT_REG_MEM, &[(1 << 4) | func, lo(addr), hi(addr), reference, mask, 10])
}

/// WAIT_REG_MEM64 against memory: the reference and the mask are 64-bit.
fn wait64(func: u32, addr: u64, reference: u64, mask: u64) -> Vec<u32> {
    pkt(op::WAIT_REG_MEM64, &[(1 << 4) | func, lo(addr), hi(addr), lo(reference), hi(reference), lo(mask), hi(mask), 10])
}

/// Whether each function of PAL's enum is met, by the value being below, equal to or above the reference (columns): the table of the enum's names.
const MET: [[bool; 3]; 7] = [
    [true, true, true],    // 0 always_pass
    [true, false, false],  // 1 less_than_ref_value
    [true, true, false],   // 2 less_than_equal_to_the_ref_value
    [false, true, false],  // 3 equal_to_the_reference_value
    [true, false, true],   // 4 not_equal_reference_value
    [false, true, true],   // 5 greater_than_or_equal_reference_value
    [false, false, true],  // 6 greater_than_reference_value
];

const LABEL: u64 = BASE + 0x8_0000;

/// A wait that does not pass on a word nothing writes (the host's wait budget is zero): named `wait_word_no_writer` and the walk goes on; a wait
/// that passes names nothing.
fn run_wait(stream: &[u32], word: &[u32]) -> Rig {
    let mut rig = Rig::new();
    rig.host.put(LABEL, word);
    rig.run(stream);
    assert_eq!(rig.counts().waits, 1);
    rig
}

fn assert_wait(rig: &Rig, met: bool, what: &str) {
    let want: Vec<(String, u64)> = if met { vec![] } else { vec![("wait_word_no_writer".to_string(), 1)] };
    assert_eq!(named_skips(rig), want, "{what}: {}", if met { "met" } else { "not met" });
}

/// Functions 0 to 6 against a 32-bit word with the value below, equal to and above the reference; function 7 is refused at once whatever the word
/// holds.
#[test]
fn cp_rules_wait_functions_0_to_6_below_equal_above_and_function_7_refused() {
    let reference = 5u32;
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [4u32, 5, 6].into_iter().enumerate() {
            let rig = run_wait(&wait32(func as u32, LABEL, reference, 0xFFFF_FFFF), &[value]);
            assert_wait(&rig, row[case], &format!("func {func} value {value} reference {reference}"));
        }
    }
    for value in [4u32, 5, 6] {
        let rig = run_wait(&wait32(7, LABEL, reference, 0xFFFF_FFFF), &[value]);
        assert_eq!(named_skips(&rig), vec![("wait_function_undefined".to_string(), 1)], "func 7 value {value}");
        let rig = run_wait(&wait64(7, LABEL, reference as u64, u64::MAX), &[value, 0]);
        assert_eq!(named_skips(&rig), vec![("wait_function_undefined".to_string(), 1)], "func 7 (64-bit) value {value}");
    }
}

/// The compare is made on `value & mask` against `reference & mask`: the cases are chosen so that the order of the unmasked words is the opposite of
/// the order of the masked ones.
#[test]
fn cp_rules_wait_compare_is_made_under_the_mask() {
    // Mask 0xFF, reference 0x1005 (masked 5). Below: 0x9003 (masked 3, unmasked above the reference); equal: 0x9005 (unmasked above); above:
    // 0x0107 (masked 7, unmasked below).
    let (reference, mask) = (0x1005u32, 0xFFu32);
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [0x9003u32, 0x9005, 0x0107].into_iter().enumerate() {
            let rig = run_wait(&wait32(func as u32, LABEL, reference, mask), &[value]);
            assert_wait(&rig, row[case], &format!("masked func {func} value {value:#x}"));
        }
    }
    // The same words with the whole word as the mask follow the unmasked order: 0x9003 and 0x9005 are above 0x1005, 0x0107 below it.
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [0x0107u32, 0x1005, 0x9003].into_iter().enumerate() {
            let rig = run_wait(&wait32(func as u32, LABEL, reference, 0xFFFF_FFFF), &[value]);
            assert_wait(&rig, row[case], &format!("unmasked func {func} value {value:#x}"));
        }
    }
}

/// WAIT_REG_MEM64 compares eight bytes: the order of the words is decided by the high dword where the low dwords order the other way, and the mask
/// is 64-bit. A 32-bit wait on the same memory reads the low dword only (the must-change-nothing case).
#[test]
fn cp_rules_wait64_compares_eight_bytes_under_a_64_bit_mask() {
    let reference = 0x2_0000_0005u64;
    // Below: 0x1_FFFF_FFFF (the low dword is above 5); equal; above: 0x3_0000_0000 (the low dword is below 5).
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [0x1_FFFF_FFFFu64, 0x2_0000_0005, 0x3_0000_0000].into_iter().enumerate() {
            let rig = run_wait(&wait64(func as u32, LABEL, reference, u64::MAX), &[lo(value), hi(value)]);
            assert_wait(&rig, row[case], &format!("64-bit func {func} value {value:#x}"));
        }
    }
    // A mask of the low dword: the compare is of the low dwords (3, 5, 7 against 5), whatever the high dword holds.
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [0x9_0000_0003u64, 0x1_0000_0005, 0x0_0000_0007].into_iter().enumerate() {
            let rig = run_wait(&wait64(func as u32, LABEL, reference, 0xFFFF_FFFF), &[lo(value), hi(value)]);
            assert_wait(&rig, row[case], &format!("64-bit low mask func {func} value {value:#x}"));
        }
    }
    // A mask of the high dword: the compare is of the high dwords (1, 2, 3 against 2), whatever the low dword holds.
    for (func, row) in MET.iter().enumerate() {
        for (case, value) in [0x1_FFFF_FFFFu64, 0x2_0000_0000, 0x3_0000_0001].into_iter().enumerate() {
            let rig = run_wait(&wait64(func as u32, LABEL, reference, 0xFFFF_FFFF_0000_0000), &[lo(value), hi(value)]);
            assert_wait(&rig, row[case], &format!("64-bit high mask func {func} value {value:#x}"));
        }
    }
    // The same memory read by a 32-bit wait: only the low dword (0xFFFF_FFFF) takes part, so "greater than 0" is met where the 64-bit wait on
    // "greater than the reference" is not.
    let word = [0xFFFF_FFFFu32, 1];
    assert_wait(&run_wait(&wait32(6, LABEL, 0, 0xFFFF_FFFF), &word), true, "32-bit func 6 on the low dword");
    assert_wait(&run_wait(&wait64(6, LABEL, reference, u64::MAX), &word), false, "64-bit func 6 on both dwords");
}

// ---------------------------------------------------------------------------------------------
// Addresses the host does not map
// ---------------------------------------------------------------------------------------------

/// Mapped memory ends at `MAPPED_END`; the guest's space (valid) goes on to `VALID_END`: an address between them is valid and unmapped, one at or
/// past `VALID_END` is outside the space.
const MAPPED_END: u64 = BASE + 0x10_0000;
const VALID_END: u64 = BASE + 0x20_0000;

fn limited() -> Rig {
    let rig = Rig::new();
    rig.host.set_limits(VALID_END, MAPPED_END);
    rig
}

/// WRITE_DATA to memory the host does not map is named `write_data_outside_memory` and writes nothing, not even the words that would fit: an
/// address that is valid and unmapped, one outside the space, and a run that straddles the end of the mapped memory. A run that ends exactly at the
/// end, and one word at the last dword, are written.
#[test]
fn cp_rules_write_data_to_unmapped_memory_is_named_and_writes_nothing() {
    for (what, at, values) in [
        ("valid and unmapped", MAPPED_END, vec![0xA1u32]),
        ("outside the space", VALID_END + 0x1000, vec![0xA1]),
        ("a run past the end", MAPPED_END - 4, vec![0xA1, 0xA2]),
        ("a long run past the end", MAPPED_END - 8, vec![0xA1, 0xA2, 0xA3]),
    ] {
        let mut rig = limited();
        rig.run(&write_data_mem(at, &values));
        assert_eq!(named_skips(&rig), vec![("write_data_outside_memory".to_string(), 1)], "{what}");
        assert_eq!(rig.counts().labels, 0, "{what}");
        for k in 0..4 {
            assert_eq!(rig.host.get(at + 4 * k), 0, "{what}: nothing is written (dword {k})");
        }
        assert!(!rig.reader.book.known(at), "{what}");
    }
    // Must change nothing: a run that ends exactly at the end of the mapped memory and one word at its last dword are written.
    let mut fit = limited();
    fit.run(&write_data_mem(MAPPED_END - 8, &[0xA1, 0xA2]));
    assert!(fit.reader.skips.is_empty(), "{:?}", fit.reader.skips);
    assert_eq!((fit.host.get(MAPPED_END - 8), fit.host.get(MAPPED_END - 4), fit.counts().labels), (0xA1, 0xA2, 1));
    let mut last = limited();
    last.run(&write_data_mem(MAPPED_END - 4, &[0xB1]));
    assert!(last.reader.skips.is_empty(), "{:?}", last.reader.skips);
    assert_eq!((last.host.get(MAPPED_END - 4), last.counts().labels), (0xB1, 1));
}

fn write_data_mem(addr: u64, values: &[u32]) -> Vec<u32> {
    let mut payload = vec![5u32 << 8, lo(addr), hi(addr)];
    payload.extend_from_slice(values);
    pkt(op::WRITE_DATA, &payload)
}

/// RELEASE_MEM whose data is written (data_sel 1: a 32-bit label, 2: a 64-bit label, 3: the GPU timestamp) to memory the host does not map is named
/// `release_mem_outside_memory` and writes nothing (the rule checks the eight bytes the widest form takes); the same packet at a mapped address
/// writes the labels, while data_sel 3 (and 4) comes from the device stamp and with no device is named `gpu_stamp_not_measured`, counted, and writes
/// nothing.
#[test]
fn cp_rules_release_mem_to_unmapped_memory_is_named_and_writes_nothing() {
    for data_sel in [1u32, 2, 3] {
        for (what, at) in [("valid and unmapped", MAPPED_END), ("outside the space", VALID_END + 0x1000), ("straddling the end", MAPPED_END - 4)] {
            // PAL `PM4_ME_RELEASE_MEM` ordinal4: the 64-bit layout (data_sel 2) reserves address bits 2:0, so an address with bit 2 set is refused by
            // the reserved-bits rule (`release_mem_address_reserved_bits`) before the memory is looked at; a 64-bit write at an 8-aligned address cannot
            // straddle the end of the mapped memory (its end is 8-aligned). The case is pinned for that form below.
            if data_sel == 2 && at & 4 != 0 {
                continue;
            }
            let mut rig = limited();
            rig.run(&release(at, 0x1122_3344_5566_7788, data_sel, 0, 0));
            let named: Vec<(String, u64)> = named_skips(&rig).into_iter().filter(|(n, _)| n == "release_mem_outside_memory").collect();
            assert_eq!(named, vec![("release_mem_outside_memory".to_string(), 1)], "data_sel {data_sel}: {what}");
            assert_eq!((rig.counts().labels, rig.counts().timestamps, rig.counts().release_mem), (0, 0, 1), "data_sel {data_sel}: {what}");
            for k in 0..3 {
                assert_eq!(rig.host.get(at + 4 * k), 0, "data_sel {data_sel}: {what}: nothing is written (dword {k})");
            }
        }
        if data_sel == 2 {
            let mut rig = limited();
            rig.run(&release(MAPPED_END - 4, 0x1122_3344_5566_7788, 2, 0, 0));
            let skips = named_skips(&rig);
            assert_eq!(skips.iter().filter(|(n, _)| n == "release_mem_address_reserved_bits").count(), 1, "{skips:?}");
            assert_eq!(skips.iter().filter(|(n, _)| n == "release_mem_outside_memory").count(), 0, "{skips:?}");
            assert_eq!((rig.counts().labels, rig.host.get(MAPPED_END - 4), rig.host.get(MAPPED_END)), (0, 0, 0));
        }
        // Must change nothing: eight bytes below the end of the mapped memory are written.
        let mut ok = limited();
        ok.run(&release(MAPPED_END - 8, 0x1122_3344_5566_7788, data_sel, 0, 0));
        assert_eq!(named_skips(&ok).into_iter().filter(|(n, _)| n == "release_mem_outside_memory").count(), 0, "data_sel {data_sel}");
        match data_sel {
            1 => assert_eq!((ok.host.get(MAPPED_END - 8), ok.host.get(MAPPED_END - 4), ok.counts().labels), (0x5566_7788, 0, 1)),
            2 => assert_eq!((ok.host.rd64(MAPPED_END - 8), ok.counts().labels), (0x1122_3344_5566_7788, 1)),
            // The GPU timestamp comes from the device stamp; this rig has no device, so it is named, counted and nothing is written.
            _ => {
                assert_eq!((ok.host.rd64(MAPPED_END - 8), ok.counts().timestamps, ok.counts().labels), (0, 1, 0));
                let measured: Vec<(String, u64)> = named_skips(&ok).into_iter().filter(|(n, _)| n == "gpu_stamp_not_measured").collect();
                assert_eq!(measured, vec![("gpu_stamp_not_measured".to_string(), 1)]);
            }
        }
    }
}
