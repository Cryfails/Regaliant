//! `Spec::lane_pad`: a compute group that is not a whole number of 32-lane subgroups runs padded to whole ones (the thread count
//! rounded up to the next multiple of 32 as the workgroup's one row), the invocations past the group start with EXEC off, and a group that
//! is whole, or a program with no subgroup operation, is translated as it was.

use super::tests::cs_spec;
use super::*;

fn op(name: &str) -> u32 {
    crate::tables::VOP3.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
}

/// `v_readlane_b32 s8, v1, s4; v_mov_b32 v2, 1.0; s_endpgm`: a lane read with the lane in an SGPR (a subgroup shuffle in wave32).
fn lane_read_words() -> Vec<u32> {
    vec![0xd500_0000 | op("v_readlane_b32_e64") << 16 | 8, 0x101 | 4 << 9, 0x7E0402F2, 0xbf81_0000]
}

/// `v_readfirstlane_b32 s8, v1; v_mov_b32 v2, 1.0; s_endpgm`: the wave's first active lane by a ballot (every wave size).
fn first_lane_words() -> Vec<u32> {
    vec![0x7E10_0501, 0x7E0402F2, 0xbf81_0000]
}

/// `v_mov_b32 v2, 1.0; s_endpgm`: no subgroup operation.
fn plain_words() -> Vec<u32> {
    vec![0x7E0402F2, 0xbf81_0000]
}

fn spec(local: [u32; 3], wave64: bool, pad: bool) -> Spec {
    let mut s = cs_spec(local);
    s.wave64 = wave64;
    s.lane_identity = true;
    s.lane_pad = pad;
    s
}

fn make(words: &[u32], s: &Spec) -> Output {
    let code = crate::decode_program(words).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    translate(&code, &plan, s).unwrap()
}

/// The local size the module declares (OpExecutionMode LocalSize, mode 17).
fn local_size(spirv: &[u32]) -> Vec<u32> {
    let mut i = 5;
    while i < spirv.len() {
        let (wc, opcode) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
        if opcode == 16 && spirv[i + 2] == 17 {
            return spirv[i + 3..i + wc].to_vec();
        }
        i += wc.max(1);
    }
    panic!("no LocalSize")
}

fn count(spirv: &[u32], opcode: u32) -> usize {
    let (mut i, mut n) = (5, 0);
    while i < spirv.len() {
        n += usize::from(spirv[i] & 0xFFFF == opcode);
        i += ((spirv[i] >> 16) as usize).max(1);
    }
    n
}

const OP_U_LESS_THAN: u32 = 176;

#[test]
fn a_partial_group_with_a_subgroup_operation_says_it_needs_the_padding_and_a_padded_one_is_proven() {
    for (threads, wave64) in [(2u32, false), (20, false), (20, true), (48, true), (40, false), (100, true)] {
        let local = [threads, 1, 1];
        let words = first_lane_words();
        let unpadded = make(&words, &spec(local, wave64, false));
        assert!(unpadded.pad_needed, "{threads} wave64 {wave64}");
        assert!(unpadded.warnings.iter().any(|w| w.contains("not a whole number of 32-lane subgroups")), "{:?}", unpadded.warnings);
        assert_eq!(unpadded.group_padded_lanes, 0);
        assert_eq!(local_size(&unpadded.spirv), vec![threads, 1, 1]);
        let padded = make(&words, &spec(local, wave64, true));
        let rows = threads.next_multiple_of(32);
        assert!(!padded.pad_needed, "{threads}");
        assert!(padded.warnings.is_empty(), "{threads}: {:?}", padded.warnings);
        assert_eq!(padded.group_padded_lanes, rows - threads, "{threads}");
        // One row of whole subgroups: REQUIRE_FULL_SUBGROUPS' local size in X is a multiple of the required subgroup size.
        assert_eq!(local_size(&padded.spirv), vec![rows, 1, 1], "{threads}");
        assert_eq!(local_size(&padded.spirv)[0] % 32, 0);
    }
}

#[test]
fn a_three_dimensional_group_is_one_padded_row() {
    // 5 x 3 x 2 = 30 threads, 2 padded.
    let padded = make(&first_lane_words(), &spec([5, 3, 2], false, true));
    assert_eq!(local_size(&padded.spirv), vec![32, 1, 1]);
    assert_eq!(padded.group_padded_lanes, 2);
    assert!(padded.warnings.is_empty(), "{:?}", padded.warnings);
}

#[test]
fn the_invocations_past_the_group_start_with_their_exec_bit_off() {
    // The padded module compares the thread index with the thread count once (the entry EXEC bit); the unpadded one has no such compare.
    let words = first_lane_words();
    let unpadded = make(&words, &spec([20, 1, 1], false, false));
    let padded = make(&words, &spec([20, 1, 1], false, true));
    assert_eq!(count(&padded.spirv, OP_U_LESS_THAN), count(&unpadded.spirv, OP_U_LESS_THAN) + 1);
}

#[test]
fn a_group_of_whole_subgroups_is_the_module_it_was_with_or_without_the_flag() {
    for (threads, wave64) in [(32u32, false), (64, true), (96, false), (96, true), (128, true)] {
        let local = [threads, 1, 1];
        let off = make(&first_lane_words(), &spec(local, wave64, false));
        let on = make(&first_lane_words(), &spec(local, wave64, true));
        assert_eq!(off.spirv, on.spirv, "{threads} wave64 {wave64}");
        assert!(!off.pad_needed && !on.pad_needed);
        assert_eq!((off.group_padded_lanes, on.group_padded_lanes), (0, 0));
        assert_eq!(local_size(&off.spirv), vec![threads, 1, 1]);
    }
    // A group of 3D whole subgroups is one row of its threads, as before.
    assert_eq!(local_size(&make(&first_lane_words(), &spec([8, 4, 3], false, true)).spirv), vec![96, 1, 1]);
}

#[test]
fn a_partial_group_with_no_subgroup_operation_is_as_it_was() {
    // A group of one thread reads its first lane from itself (its wave has the one lane): no subgroup operation either.
    let one = make(&first_lane_words(), &spec([1, 1, 1], false, false));
    assert!(!one.pad_needed && one.warnings.is_empty(), "{:?}", one.warnings);
    for (threads, wave64) in [(1u32, false), (20, false), (48, true)] {
        let local = [threads, 1, 1];
        let off = make(&plain_words(), &spec(local, wave64, false));
        assert!(!off.pad_needed && off.warnings.is_empty(), "{threads}: {:?}", off.warnings);
        assert_eq!(local_size(&off.spirv), vec![threads, 1, 1]);
        // The runtime sets the flag only where the translation says it needs it; without it the module has the thread count as its local size.
        assert_eq!(off.group_padded_lanes, 0);
    }
}

#[test]
fn the_flag_does_nothing_outside_lane_identity_and_compute_groups() {
    // No lane identity: the flag is not read; the old numbering and local size.
    let mut s = spec([20, 1, 1], false, true);
    s.lane_identity = false;
    let o = make(&first_lane_words(), &s);
    assert_eq!(local_size(&o.spirv), vec![20, 1, 1]);
    assert_eq!(o.group_padded_lanes, 0);
}

#[test]
fn the_flag_is_in_the_words_and_the_hash_only_when_set() {
    let off = spec([20, 1, 1], false, false);
    let on = spec([20, 1, 1], false, true);
    assert_ne!(off.to_words(), on.to_words());
    assert_eq!(Spec::from_words(&on.to_words()).as_ref(), Some(&on));
    assert_eq!(Spec::from_words(&off.to_words()).as_ref(), Some(&off));
    let hash = |s: &Spec| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    };
    assert_ne!(hash(&off), hash(&on));
}

/// A wave64 read of a lane with no work-item (a 48-thread group's lane 55) by an SGPR lane select is masked to 0: the module compares the
/// source lane's thread index with the thread count. A group of whole waves, and a lane that is an inline constant, are as they were.
#[test]
fn a_lane_read_of_an_absent_lane_is_masked_and_only_there() {
    // v_readlane_b32 s8, v1, s4 in wave64 compute (workgroup exchange or the subgroup path): partial wave.
    let partial = make(&lane_read_words(), &spec([48, 1, 1], true, true));
    let whole = make(&lane_read_words(), &spec([64, 1, 1], true, true));
    assert!(count(&partial.spirv, OP_U_LESS_THAN) > count(&whole.spirv, OP_U_LESS_THAN));
    // An inline constant lane (lane 3): the read of a lane that exists, no mask.
    let inline = [0xd500_0000 | op("v_readlane_b32_e64") << 16 | 8, 0x101 | (128 + 3) << 9, 0xbf81_0000];
    let a = make(&inline, &spec([48, 1, 1], true, true));
    let b = make(&inline, &spec([64, 1, 1], true, true));
    assert_eq!(count(&a.spirv, OP_U_LESS_THAN), count(&b.spirv, OP_U_LESS_THAN) + 1, "only the entry EXEC compare");
}
