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

/// Preparing a shader with the decision log must produce exactly the module
/// that the normal loader validates, including both full and tail bodies.
#[test]
fn store_trace_and_plain_reload_emit_identical_partial_groups() {
    for (words, tail) in [(plain_words(), true), (barrier_words(), false), (barrier_words(), true)] {
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut s = spec([64, 1, 1], tail);
        s.known_active = true;
        let plain = translate(&code, &plan, &s).unwrap();
        let mut batch = crate::seal::WitnessBatch::default();
        let logged = emission_seal::translate_inputs::<false>(
            &code, &plan, &s, SgFrame::Exact32, 0, false, &mut batch, false,
            |_| None, |_| Vec::new(), |_| {},
        ).unwrap();
        assert!(logged.spirv == plain.spirv,
            "tail={tail}, barriers prepared={} normal={}, words prepared={} normal={}",
            count(&logged.spirv, OP_CONTROL_BARRIER), count(&plain.spirv, OP_CONTROL_BARRIER),
            logged.spirv.len(), plain.spirv.len());
    }
}

#[test]
fn large_texel_program_shares_the_guarded_body_in_store_and_reload() {
    // s_barrier prevents early return. Each buffer_load_format_x v4, v0, s[0:3] idxen
    // needs both a view and a raw path. There are no writes to EXEC in this fixture.
    for (loads, bodies) in [(1, 2), (partial_tail::SHARE_TEXEL_SITES, 1)] {
        let mut words = vec![0xBF8A_0000];
        for _ in 0..loads {
            words.extend([0xE000_2000, 0x8000_0400]);
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut s = spec([64, 1, 1], true);
        s.user_sgprs = 8;
        s.known_active = true;
        s.addresses = true;
        s.resources = plan.resources.iter().map(|r| match r.kind {
            ResKind::Global => ResSpec::Global,
            _ if r.formatted => ResSpec::Buffer { format: FORMAT_NATIVE, dst_sel: 0xFAC },
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        }).collect();
        let plain = translate(&code, &plan, &s).unwrap();
        assert!(plain.partial_tail && has_member_at(&plain.spirv, ring::PUSH_CS_PARTIAL));
        assert_eq!(count(&plain.spirv, OP_CONTROL_BARRIER), bodies);
        assert_eq!(plain.known_active > 0, bodies == 2);
        let mut batch = crate::seal::WitnessBatch::default();
        let mut format_plans = 0;
        let logged = emission_seal::translate_inputs::<false>(
            &code, &plan, &s, SgFrame::Exact32, 0, false, &mut batch, false,
            |decision| {
                if let emission_seal::TranslationDecision::Emission { row: "shader.translation.inputs:translation_format_plan", .. } = decision {
                    format_plans += 1;
                }
                None
            }, |_| Vec::new(), |_| {},
        ).unwrap();
        assert_eq!(format_plans, 1);
        assert!(logged.spirv == plain.spirv, "{loads} loads: store and reload differ");
        if bodies == 1 {
            // The existing no-shortcut translation keeps the packed tail, lane predicates
            // and barrier. Neither launch may acquire an early return or skip the guards.
            s.known_active = false;
            let guarded = translate(&code, &plan, &s).unwrap();
            assert!(plain.spirv == guarded.spirv, "shared body differs from guarded reference");
        }
    }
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

const OP_U_DIV: u32 = 134;
const OP_U_MOD: u32 = 137;
const OP_SELECTION_MERGE: u32 = 247;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_CONTROL_BARRIER: u32 = 224;

/// `s_barrier; v_mov_b32 v2, v1; s_endpgm`: a workgroup barrier, so no invocation of the group may leave early.
fn barrier_words() -> Vec<u32> {
    vec![0xBF8A_0000, 0x7E040301, 0xbf81_0000]
}

/// `v_readfirstlane_b32 s8, v1; v_mov_b32 v2, 1.0; s_endpgm`: reads the wave's lane layout.
fn first_lane_words() -> Vec<u32> {
    vec![0x7E10_0501, 0x7E0402F2, 0xbf81_0000]
}

/// `v_cmp_lt_f32 vcc, v0, v1; v_mov_b32 v0, vcc_lo; s_endpgm`: a lane mask read as a value (wave-mask mode).
fn mask_value_words() -> Vec<u32> {
    use crate::tables::*;
    let find = |table: &[(u16, &str)], name: &str| table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0 as u32;
    vec![(0x3E << 25) | (find(VOPC, "v_cmp_lt_f32") << 17) | (1 << 9) | 256, (0x3F << 25) | (find(VOP1, "v_mov_b32") << 9) | 106, (0x17F << 23) | (1 << 16)]
}

#[test]
fn the_flag_adds_the_push_word_and_one_uniform_tail_branch_for_every_shape_of_group() {
    for local in [[64u32, 1, 1], [8, 4, 1], [8, 4, 2], [1, 4, 2], [1, 1, 7], [5, 3, 1]] {
        let off = make(&plain_words(), &spec(local, false));
        let on = make(&plain_words(), &spec(local, true));
        assert!(!off.partial_tail && on.partial_tail, "{local:?}");
        assert!(!has_member_at(&off.spirv, 4), "{local:?}: the module without the flag has no word at byte 4");
        assert!(has_member_at(&on.spirv, 4), "{local:?}: the push word is at byte 4 (`ring::PUSH_CS_PARTIAL`)");
        assert_eq!(ring::PUSH_CS_PARTIAL, 4);
        // The tail entry is selection-structured branches on push-constant values (uniform for the whole launch): at least the word test.
        assert!(count(&on.spirv, OP_SELECTION_MERGE) >= count(&off.spirv, OP_SELECTION_MERGE) + 2, "{local:?}");
        assert!(count(&on.spirv, OP_BRANCH_CONDITIONAL) >= count(&off.spirv, OP_BRANCH_CONDITIONAL) + 2, "{local:?}");
        // The divisions by the tail group's own (run-time) extents exist only in the module with the flag.
        // (A group of one axis only on Z needs none: its id is the thread index.)
        if local != [1, 1, 7] {
            assert!(count(&on.spirv, OP_U_DIV) + count(&on.spirv, OP_U_MOD) > count(&off.spirv, OP_U_DIV) + count(&off.spirv, OP_U_MOD), "{local:?}");
        }
        // A program that has no use for another invocation of the group leaves the invalid ones out (the early-exit form).
        assert_eq!(count(&on.spirv, OP_RETURN), count(&off.spirv, OP_RETURN) + 1, "{local:?}: the early exit");
    }
}

#[test]
fn the_packed_tail_group_for_every_count() {
    // The model of what the entry emits (`partial_tail::layout`): for every count of every axis and both wave sizes, the valid invocations are
    // the first n, their thread ids are all different and inside the counts, the waves are ceil(n / wave), first_wave is on wave 0 only.
    for local in [[8u32, 4, 2], [64, 1, 1], [5, 3, 1], [1, 4, 2], [1, 1, 7], [32, 2, 1]] {
        for wave in [32u32, 64] {
            let product: u32 = local.iter().product();
            let axis = |k: usize| if local[k] <= 1 { 0..1 } else { 0..local[k] };
            for cx in axis(0) {
                for cy in axis(1) {
                    for cz in axis(2) {
                        let counts = [cx, cy, cz];
                        let p: Vec<u32> = (0..3).map(|k| if local[k] <= 1 { 1 } else if counts[k] == 0 { local[k] } else { counts[k] }).collect();
                        let n = p[0] * p[1] * p[2];
                        let mut seen = std::collections::HashSet::new();
                        for idx in 0..product.next_multiple_of(wave) {
                            let l = super::partial_tail::layout(idx, local, counts, wave);
                            assert_eq!(l.n, n, "{local:?} {counts:?}");
                            assert_eq!(l.valid, idx < n, "{local:?} {counts:?} idx {idx}");
                            assert_eq!(l.waves, n.div_ceil(wave));
                            assert_eq!(l.size_word >> 31 != 0, idx < wave, "first_wave on the first wave only");
                            assert_eq!(l.size_word & 63, l.waves);
                            if l.valid {
                                assert!(l.ids[0] < p[0] && l.ids[1] < p[1] && l.ids[2] < p[2], "{local:?} {counts:?} idx {idx}: {:?}", l.ids);
                                assert!(seen.insert(l.ids), "{local:?} {counts:?}: thread ids are unique");
                            }
                        }
                        assert_eq!(seen.len() as u32, n);
                    }
                }
            }
        }
    }
    // The first lanes of the wave-mask entry: no shift by 32 or more is needed for any count.
    for (n, wave64, lo, hi) in [(1u32, false, 1u32, 0u32), (31, false, 0x7FFF_FFFF, 0), (32, false, u32::MAX, 0), (33, true, u32::MAX, 1), (63, true, u32::MAX, 0x7FFF_FFFF), (64, true, u32::MAX, u32::MAX)] {
        assert_eq!(super::partial_tail::first_lanes(n, wave64), (lo, hi), "{n} wave64 {wave64}");
    }
}

#[test]
fn a_lane_layout_program_and_a_thread_group_size_word_are_taken() {
    for (local, wave64) in [([64u32, 1, 1], true), ([8, 4, 1], false), ([40, 1, 1], false)] {
        let mut s = spec(local, true);
        s.wave64 = wave64;
        let plain = make(&first_lane_words(), &s);
        assert!(plain.partial_tail, "{local:?}: v_readfirstlane");
        // RSRC2.TG_SIZE_EN (bit 10): the size word is made for the tail group at run time (more integer work than the module without the flag).
        let mut sized = s.clone();
        sized.cs_rsrc2 |= 1 << 10;
        let (with_flag, without) = (make(&plain_words(), &sized), make(&plain_words(), &{ let mut o = sized.clone(); o.partial_tail = false; o }));
        assert!(with_flag.partial_tail && !without.partial_tail, "{local:?}");
        assert!(with_flag.spirv.len() > without.spirv.len());
        // The lane-layout program is not in the early-exit form (its waves must stay whole): no OpReturn beyond the program's own.
        let mut off_s = s.clone();
        off_s.partial_tail = false;
        assert_eq!(count(&plain.spirv, OP_RETURN), count(&make(&first_lane_words(), &off_s).spirv, OP_RETURN), "{local:?}");
    }
}

#[test]
fn a_wave_mask_module_takes_the_word() {
    for (threads, wave64) in [(20u32, false), (40, true), (64, true), (1 + 31, false)] {
        let (mut off_s, mut on_s) = (spec([threads, 1, 1], false), spec([threads, 1, 1], true));
        off_s.wave64 = wave64;
        on_s.wave64 = wave64;
        let (off, on) = (make(&mask_value_words(), &off_s), make(&mask_value_words(), &on_s));
        assert!(off.wave_masks && on.wave_masks, "{threads}");
        assert!(on.partial_tail && !off.partial_tail, "{threads} wave64 {wave64}: no wave-mask module declines the tail word");
        assert!(has_member_at(&on.spirv, 4));
        // The entry mask of the first n lanes is built with selects of masks shifted by 0 to 31 only.
        assert!(count(&on.spirv, OP_SELECT) >= count(&off.spirv, OP_SELECT) + 2, "{threads}");
        assert_eq!(count(&on.spirv, OP_RETURN), count(&off.spirv, OP_RETURN), "lanes stay in the wave");
    }
}

#[test]
fn a_subgroup_wave_module_takes_the_word() {
    let Some(words) = crate::title_words("append_kernel") else { return };
    let code = crate::decode_program(&words).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    let build = |flag: bool| {
        let mut s = spec([8, 8, 1], flag);
        s.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        s.sg_waves = true;
        translate(&code, &plan, &s).unwrap()
    };
    let (off, on) = (build(false), build(true));
    if !(off.sg_waves && on.sg_waves) {
        return;
    }
    assert!(on.partial_tail && !off.partial_tail);
    // One more subgroup ballot (of the valid invocations) for the tail group's EXEC.
    let ballots = |m: &Output| count(&m.spirv, 4421) + count(&m.spirv, 339);
    assert_eq!(ballots(&on), ballots(&off) + 1);
}

#[test]
fn a_program_that_needs_the_whole_group_keeps_every_invocation_in_the_flow() {
    // A workgroup barrier must be executed by all invocations of the group (SPIR-V OpControlBarrier): no early exit.
    let words = barrier_words();
    let (off, on) = (make(&words, &spec([64, 1, 1], false)), make(&words, &spec([64, 1, 1], true)));
    assert!(on.partial_tail);
    assert!(count(&on.spirv, OP_CONTROL_BARRIER) >= 1);
    assert_eq!(count(&on.spirv, OP_RETURN), count(&off.spirv, OP_RETURN), "no OpReturn added");
    // The post-check of the words names an early exit with a convergent operation.
    assert!(super::partial_tail::convergent_ops(&on.spirv));
    assert!(!super::partial_tail::convergent_ops(&make(&plain_words(), &spec([64, 1, 1], true)).spirv));
    assert_eq!(super::partial_tail::EARLY_EXIT_CONVERGENT, "partial_tail_early_exit_convergent");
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
fn an_early_exit_module_keeps_its_entry_shortcut_and_one_that_needs_the_group_does_not() {
    // `v_mov_b32 v2, v1; s_endpgm`: with known-active lanes the module needs no lane guard.
    let words = vec![0x7E040301, 0xbf81_0000];
    let known = |flag: bool| {
        let mut s = spec([64, 1, 1], flag);
        s.known_active = true;
        s
    };
    let (off, on) = (make(&words, &known(false)), make(&words, &known(true)));
    assert!(off.known_active > 0, "{}", off.known_active);
    assert_eq!(on.known_active, off.known_active, "an invocation with no work-item leaves, so a valid one starts as in a whole launch");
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

/// A module with the refusal ring (an unchecked buffer V#) holds subgroup reductions of the ring function (`OpGroupNonUniformBitwiseOr`, 360, and
/// elect, 333): they combine the invocations that reach them, so the module still takes the early-exit form (measured: opcode 360 is in nearly every
/// bindless module of the game that has an unchecked buffer; the post-check named it a convergent operation and refused every such module).
#[test]
fn a_module_with_the_refusal_ring_takes_the_early_exit_form() {
    let words = vec![0xBE87_03FF, 0x1000_5004, 0xBE86_0390, 0xBE84_0380, 0xBE85_0380, (0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
    let code = crate::decode_program(&words).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    let build = |flag: bool| {
        let mut s = spec([64, 1, 1], flag);
        s.addresses = true;
        s.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
        translate(&code, &plan, &s).expect("the tail word does not refuse a module with the refusal ring")
    };
    let (off, on) = (build(false), build(true));
    assert!(on.partial_tail);
    assert!(count(&on.spirv, 360) > 0, "the ring function's reduction is in the module");
    assert_eq!(count(&on.spirv, OP_RETURN), count(&off.spirv, OP_RETURN) + 1, "one OpReturn: the invocation with no work-item leaves");
    assert!(!super::partial_tail::convergent_ops(&on.spirv));
}

/// covcomp4, the two-body form: a program that needs the whole group (no early exit) keeps its entry shortcut (`known_active`) in a whole launch. The module
/// holds the body twice behind the uniform test of the push word: word 0 the body the module had before the tail word (with the shortcut), word not 0 the
/// tail body (the packed group's EXEC, no shortcut). RDNA 2 ISA 3.12.1, Table 6 (EXEC at the entry); SPIR-V: a push constant is uniform for the launch.
#[test]
fn a_program_that_needs_the_whole_group_keeps_known_active_in_a_whole_launch_by_two_bodies() {
    // (a straight-line module, and one with a branch: structured emission with blocks)
    let branchy = vec![0xBF8A_0000, 0xBF85_0001, 0x7E04_0301, 0xbf81_0000];
    for words in [barrier_words(), branchy] {
        for local in [[64u32, 1, 1], [8, 4, 2], [5, 3, 1]] {
            let known = |flag: bool, shortcut: bool| {
                let mut s = spec(local, flag);
                s.known_active = shortcut;
                s
            };
            let off = make(&words, &known(false, true));
            let on = make(&words, &known(true, true));
            assert!(off.known_active > 0, "{local:?}: the program keeps the shortcut without the word");
            assert!(on.partial_tail);
            assert_eq!(on.known_active, off.known_active, "{local:?}: a whole launch keeps every known_active pc");
            // Two bodies: the program's barrier and its return are in the module twice, behind one more uniform branch.
            assert_eq!(count(&on.spirv, OP_CONTROL_BARRIER), 2 * count(&off.spirv, OP_CONTROL_BARRIER), "{local:?}");
            assert_eq!(count(&on.spirv, OP_RETURN), count(&off.spirv, OP_RETURN) * 2, "{local:?}: each body returns");
            assert!(on.spirv.len() > off.spirv.len() && on.spirv.len() < off.spirv.len() * 3, "{local:?}: the growth is the body once more plus the tail entry");
            assert!(count(&on.spirv, OP_BRANCH_CONDITIONAL) >= count(&off.spirv, OP_BRANCH_CONDITIONAL) + 2 + 1, "{local:?}: the word's test and the tail entry's");
            // The tail entry (the packed group's ids) is in the module once.
            assert!(count(&on.spirv, OP_U_DIV) + count(&on.spirv, OP_U_MOD) > count(&off.spirv, OP_U_DIV) + count(&off.spirv, OP_U_MOD), "{local:?}");
            // OpUnreachable (255): the merge of the two bodies.
            assert_eq!(count(&on.spirv, 255), 1, "{local:?}");
            // The module is not built twice where the shortcut was never asked for (nothing to keep), nor without the word.
            let none = make(&words, &known(true, false));
            assert_eq!(count(&none.spirv, OP_CONTROL_BARRIER), count(&off.spirv, OP_CONTROL_BARRIER), "{local:?}: no shortcut asked, one body");
            assert_eq!(count(&none.spirv, 255), 0);
            assert_eq!(make(&words, &known(false, true)).spirv, off.spirv, "{local:?}: deterministic");
        }
    }
    // An early-exit module is the module it was (covcomp3): one body, the entry shortcut kept, one OpReturn more.
    let words = vec![0x7E040301, 0xbf81_0000];
    let mut s = spec([64, 1, 1], true);
    s.known_active = true;
    let early = make(&words, &s);
    assert_eq!(count(&early.spirv, 255), 0);
    assert_eq!(count(&early.spirv, OP_RETURN), 2);
}
