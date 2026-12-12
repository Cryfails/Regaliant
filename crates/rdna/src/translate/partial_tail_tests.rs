//! `Spec::partial_tail` (covcomp2): a bindless compute module of a group of more than one thread reads the per-dispatch partial-group word at byte 4 of
//! the fixed push range (`ring::PUSH_CS_PARTIAL`) and starts the invocations past its per-axis thread counts with EXEC 0 (RDNA 2 ISA, section 3.12.1,
//! Table 6: EXEC is the "workitem valid mask"); a spec without the flag, a group of one thread and the modes that are not per invocation are the
//! module they were. The launch side (the split and the word) is in `native_frame::compute` (`tail_split`).

use super::tests::cs_spec;
use super::*;

/// `v_mov_b32 v2, 1.0; s_endpgm`: no subgroup operation.
fn plain_words() -> Vec<u32> {
    vec![0x7E0402F2, 0xbf81_0000]
}

fn spec(local: [u32; 3], flag: bool) -> Spec {
    let mut s = cs_spec(local);
    s.bindless = true;
    s.partial_tail = flag;
    s
}

fn make(words: &[u32], s: &Spec) -> Output {
    let code = crate::decode_program(words).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    translate(&code, &plan, s).unwrap()
}

fn count(spirv: &[u32], opcode: u32) -> usize {
    let (mut i, mut n) = (5, 0);
    while i < spirv.len() {
        n += usize::from(spirv[i] & 0xFFFF == opcode);
        i += ((spirv[i] >> 16) as usize).max(1);
    }
    n
}

/// Whether some push constant block member has the byte offset `at` (OpMemberDecorate, Offset).
fn has_member_at(spirv: &[u32], at: u32) -> bool {
    let mut i = 5;
    while i < spirv.len() {
        let (wc, opcode) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
        // OpMemberDecorate struct member Decoration(Offset = 35) literal
        if opcode == 72 && wc >= 5 && spirv[i + 3] == 35 && spirv[i + 4] == at {
            return true;
        }
        i += wc.max(1);
    }
    false
}

const OP_I_EQUAL: u32 = 170;
const OP_U_LESS_THAN: u32 = 176;
const OP_SELECT: u32 = 169;
const OP_LOGICAL_OR: u32 = 166;

#[test]
fn the_flag_adds_the_push_word_and_one_exec_mask_for_each_axis_of_more_than_one_thread() {
    for (local, axes) in [([64u32, 1, 1], 1usize), ([8, 4, 1], 2), ([8, 4, 2], 3), ([1, 4, 2], 2), ([1, 1, 7], 1)] {
        let off = make(&plain_words(), &spec(local, false));
        let on = make(&plain_words(), &spec(local, true));
        assert!(!off.partial_tail && on.partial_tail, "{local:?}");
        assert!(!has_member_at(&off.spirv, 4), "{local:?}: the module without the flag has no word at byte 4");
        assert!(has_member_at(&on.spirv, 4), "{local:?}: the push word is at byte 4 (`ring::PUSH_CS_PARTIAL`)");
        assert_eq!(ring::PUSH_CS_PARTIAL, 4);
        // One compare of the thread id with the count, one test of the count for 0 and one or, per axis; one select of EXEC for the module.
        assert_eq!(count(&on.spirv, OP_U_LESS_THAN), count(&off.spirv, OP_U_LESS_THAN) + axes, "{local:?}");
        assert_eq!(count(&on.spirv, OP_I_EQUAL), count(&off.spirv, OP_I_EQUAL) + axes, "{local:?}");
        assert_eq!(count(&on.spirv, OP_LOGICAL_OR), count(&off.spirv, OP_LOGICAL_OR) + axes, "{local:?}");
        assert_eq!(count(&on.spirv, OP_SELECT), count(&off.spirv, OP_SELECT) + 1, "{local:?}");
    }
}

#[test]
fn a_spec_without_the_flag_a_group_of_one_thread_and_a_stage_that_is_not_bindless_compute_are_the_module_they_were() {
    // Flag clear: the words, the hash and the module are those of a spec that never had the field.
    let base = spec([8, 4, 2], false);
    assert_eq!(base.to_words(), { let mut s = base.clone(); s.partial_tail = false; s.to_words() });
    assert!(Spec::from_words(&base.to_words()).is_some_and(|s| !s.partial_tail));
    // One thread: no axis has a count; the module declines and is the module without the flag.
    let (one_off, one_on) = (make(&plain_words(), &spec([1, 1, 1], false)), make(&plain_words(), &spec([1, 1, 1], true)));
    assert!(!one_on.partial_tail);
    assert_eq!(one_off.spirv, one_on.spirv);
    // Not bindless: no fixed push layout to hold the word.
    let mut s = spec([8, 4, 2], true);
    s.bindless = false;
    let plain = make(&plain_words(), &s);
    s.partial_tail = false;
    assert!(!plain.partial_tail);
    assert_eq!(plain.spirv, make(&plain_words(), &s).spirv);
    // The flag makes a spec of another key: words and hash.
    assert_ne!(spec([8, 4, 2], true).to_words(), spec([8, 4, 2], false).to_words());
    assert_eq!(Spec::from_words(&spec([8, 4, 2], true).to_words()), Some(spec([8, 4, 2], true)));
}

#[test]
fn a_known_active_program_loses_its_entry_shortcut_under_the_mask_and_keeps_it_without() {
    // `v_mov_b32 v2, v1; s_endpgm`: with known-active lanes the module needs no lane guard; under the mask the entry EXEC bit is not known.
    let words = vec![0x7E040301, 0xbf81_0000];
    let known = |flag: bool| {
        let mut s = spec([64, 1, 1], flag);
        s.known_active = true;
        s
    };
    let (off, on) = (make(&words, &known(false)), make(&words, &known(true)));
    assert!(off.known_active > 0, "{}", off.known_active);
    assert_eq!(on.known_active, 0, "the entry EXEC bit is not known set with a partial group word");
}

/// RDNA2 ISA 3.10: writes to the trap temporaries are ignored without PRIV; the translation of a compute stage drops them.
#[test]
fn a_write_to_a_trap_temporary_is_dropped_and_a_write_to_another_register_is_not() {
    // s_mov_b32 sN, 5 (SOP1: 0xBE800000 | sdst << 16 | op 3 << 8 | src 133); s_endpgm
    let mov = |dst: u32| vec![0xBE80_0000 | dst << 16 | 3 << 8 | 133, 0xbf81_0000];
    let sz = |dst: u32| make(&mov(dst), &cs_spec([64, 1, 1])).spirv.len();
    let (ttmp0, ttmp15, s20, none) = (sz(108), sz(123), sz(20), make(&[0xbf81_0000], &cs_spec([64, 1, 1])).spirv.len());
    // (The constant 5 is in the module either way: the comparison is between registers.)
    assert_eq!(ttmp0, ttmp15, "the ends of the range are alike");
    assert!(ttmp0 < s20, "a write to a trap temporary stores nothing: {ttmp0} vs {s20}");
    assert!(ttmp0 >= none);
    assert!(sz(105) > ttmp0, "the register below the range is writable");
}
