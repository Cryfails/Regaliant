use super::*;
use crate::translate::what_if::wave_checks;
use crate::tables::{Table, SOP1, SOP2, SOPC, SOPK, SOPP};
use crate::translate::{
    tests::ps_spec, translate_for_stage, Output, SgFrame, RSRC2_LOAD_COLLISION_WAVEID, RSRC2_LOAD_INTRAWAVE_COLLISION,
};
use rspirv::{dr::Operand, spirv::Op};

const END: u32 = 0xbf81_0000;
const COMBINED_END: u32 = 0xbf9e_0000;

fn op(table: Table, name: &str) -> u32 {
    u32::from(table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0)
}

fn sop1(name: &str, dst: u32, src: u32) -> u32 {
    0xbe80_0000 | (dst << 16) | (op(SOP1, name) << 8) | src
}

fn sop2(name: &str, dst: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | (op(SOP2, name) << 23) | (dst << 16) | (b << 8) | a
}

fn sopc(name: &str, a: u32, b: u32) -> u32 {
    0xbf00_0000 | (op(SOPC, name) << 16) | (b << 8) | a
}

fn sopk(name: &str, dst: u32, imm: u16) -> u32 {
    0xb000_0000 | (op(SOPK, name) << 23) | (dst << 16) | u32::from(imm)
}

fn sopp(name: &str, imm: u16) -> u32 {
    0xbf80_0000 | (op(SOPP, name) << 16) | u32::from(imm)
}

fn branch_to(words: &mut [u32], at: usize, dest: usize) {
    let displacement = (dest as i32 - at as i32 - 1) as u16;
    words[at] = (words[at] & 0xffff_0000) | u32::from(displacement);
}

#[derive(Clone)]
struct Fixture {
    words: Vec<u32>,
    start: usize,
    packer: usize,
    n: usize,
    offset: usize,
    poll: usize,
    compare: usize,
    guard: usize,
    body: usize,
    release: usize,
}

fn fixture(wave: u32, scratch: u32, combined: bool, invert: bool, body: &[u32]) -> Fixture {
    let (p, n, r, e) = (scratch, scratch + 1, scratch + 2, scratch + 3);
    let mut words = vec![sop1("s_mov_b32", 30, 130)]; // prefix write
    let start = words.len();
    if invert {
        words.extend([sop2("s_and_b32", p, wave, 255), 1 << 31]);
    } else {
        words.push(sopc("s_bitcmp1_b32", wave, 159));
    }
    let guard = words.len();
    words.push(sopp(if invert { "s_cbranch_scc1" } else { "s_cbranch_scc0" }, 0));
    if invert {
        words.push(sopp("s_branch", 0));
        let overlap = words.len();
        branch_to(&mut words, guard, overlap);
    }
    words.extend([
        sop2("s_bfe_u32", p, wave, 255),
        0x2001c,
        sop2("s_lshl1_add_u32", p, p, 129),
    ]);
    let packer = words.len();
    words.push(sopk("s_setreg_b32", p, 25 | (2 << 11)));
    let newest = words.len();
    words.extend([sop2("s_bfe_u32", n, wave, 255), 0xa0010]);
    let offset = words.len();
    words.extend([sop2("s_nand_b32", r, wave, 255), 0x3ff, sop2("s_add_i32", n, n, r)]);
    if invert {
        words.push(sopp("s_sleep", u16::MAX));
    }
    let poll = words.len();
    if invert {
        // LLVM can emit a separate volatile read. Keep it on the same retry edge.
        words.push(sop1("s_mov_b32", e, 239));
        words.push(sop2("s_add_i32", e, e, r));
    } else {
        words.push(sop2("s_add_i32", e, 239, r));
    }
    let compare = words.len();
    words.push(sopc(if invert { "s_cmp_ge_u32" } else { "s_cmp_lt_u32" }, n, e));
    let condition = words.len();
    words.push(sopp("s_cbranch_scc1", 0));
    let retry = if invert {
        condition
    } else {
        words.extend([sopp("s_sleep", u16::MAX), sopp("s_branch", 0)]);
        words.len() - 1
    };
    let entry = words.len();
    branch_to(&mut words, guard + usize::from(invert), entry);
    if !invert {
        branch_to(&mut words, condition, entry);
    }
    branch_to(&mut words, retry, poll - usize::from(invert));
    words.extend_from_slice(body);
    let release = words.len();
    if combined {
        words.push(COMBINED_END);
    } else {
        words.extend([sopp("s_sendmsg", 7), sop1("s_mov_b32", 31, 131), END]);
    }
    Fixture {
        words,
        start,
        packer,
        n: newest,
        offset,
        poll,
        compare,
        guard,
        body: entry,
        release,
    }
}

fn spec(user: u16, base: u16, loads: u32, ordered: bool) -> Spec {
    let mut s = ps_spec(&[]);
    s.user_sgprs = user;
    s.user_base = base;
    s.cs_rsrc2 = loads;
    s.pops_interlock = ordered;
    s
}

fn native(words: &[u32], spec: &Spec, memory_model: bool) -> R<Output> {
    let code = crate::decode_native_program(words).unwrap();
    let plan = crate::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
    translate_for_stage(&code, &plan, spec, SgFrame::Exact32, 32, memory_model)
}

pub(in crate::translate) fn emission_fixture() -> (Vec<Inst>, super::super::Plan, Spec, u32) {
    let store = [0xe070_2000, 0x8000_0100];
    let f = fixture(5, 10, true, false, &store);
    let mut mode = spec(4, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    let code = crate::decode_native_program(&f.words).unwrap();
    let plan = crate::analysis::analyze(&code, mode.user_sgprs, mode.user_base);
    mode.resources = plan.resources.iter().map(|_| super::super::ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
    (code, plan, mode, (f.body * 4) as u32)
}

fn reason(words: &[u32], spec: &Spec) -> Option<&'static str> {
    native(words, spec, true).err().as_deref().and_then(refusal)
}

#[test]
fn pops_wait_and_release_bound_the_same_operations() {
    for (user, base, scratch) in [(0, 0, 10), (4, 0, 12), (4, 8, 22)] {
        for combined in [false, true] {
            for invert in [false, true] {
                let f = fixture(
                    u32::from(user + base + 1),
                    scratch,
                    combined,
                    invert,
                    &[sop1("s_mov_b32", 29, 132)],
                );
                let s = spec(user, base, RSRC2_LOAD_COLLISION_WAVEID, true);
                let o = native(&f.words, &s, false).unwrap();
                assert_eq!(o.pops_delivery_mask, WAVE_DELIVERY);
                assert!(o.warnings.is_empty(), "{:?}", o.warnings);
                let m = rspirv::dr::load_words(&o.spirv).unwrap();
                assert!(m.execution_modes.iter().any(|i| i
                    .operands
                    .contains(&Operand::ExecutionMode(spirv::ExecutionMode::PixelInterlockOrderedEXT))));
                assert_eq!(m.functions[0].blocks.len(), 1, "the guest back edge disappeared");
                let ops: Vec<_> = m.functions[0].blocks[0]
                    .instructions
                    .iter()
                    .map(|i| i.class.opcode)
                    .collect();
                let begin = ops
                    .iter()
                    .position(|op| *op == Op::BeginInvocationInterlockEXT)
                    .unwrap();
                let end = ops.iter().position(|op| *op == Op::EndInvocationInterlockEXT).unwrap();
                assert_eq!(
                    &ops[begin..=end],
                    &[
                        Op::BeginInvocationInterlockEXT,
                        Op::Store,
                        Op::EndInvocationInterlockEXT
                    ]
                );
                assert_eq!(ops[begin - 1], Op::Store);
                assert_eq!(ops[end + 1], if combined { Op::Return } else { Op::Store });
                assert_eq!(
                    ops.iter()
                        .filter(|&&op| op == Op::BeginInvocationInterlockEXT || op == Op::EndInvocationInterlockEXT)
                        .count(),
                    2
                );
            }
        }
    }
}

#[test]
fn pops_reference_packer_and_wrap_use_all_field_values() {
    let packer = |w: u32| 1 | (((w >> 28) & 3) << 1);
    let ready = |current: u32, newest: u32, exiting: u32| {
        let remap = !current;
        exiting.wrapping_add(remap) > newest.wrapping_add(remap)
    };
    for id in 0..4 {
        for did_overlap in [0u32, 1] {
            let w = (did_overlap << 31) | (id << 28) | (1023 << 16) | 1;
            assert_eq!(packer(w), [1, 3, 5, 7][id as usize]);
            assert_eq!(w >> 31 != 0, did_overlap != 0);
        }
    }
    assert_eq!(
        0x80000002u32 & 7,
        2,
        "the old fixture disables POPS on an overlapping wave"
    );
    for (c, n, e, want) in [
        (1, 1023, 1022, false),
        (1, 1023, 1023, false),
        (1, 1023, 0, true),
        (15, 12, 11, false),
        (15, 12, 12, false),
        (15, 12, 13, true),
        (1023, 0, 1023, true),
    ] {
        assert_eq!(ready(c, n, e), want, "{c} {n} {e}");
    }
}

#[test]
fn pops_unproved_shapes_do_not_build_modules() {
    let s = spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    let body = [sop1("s_mov_b32", 29, 132)];
    let f = fixture(1, 10, false, false, &body);
    let cases = [
        (f.start, sopc("s_bitcmp1_b32", 1, 158)),
        (f.n + 1, 0x90010),
        (f.offset + 1, 0x7ff),
        (f.compare, sopc("s_cmp_lt_i32", 11, 13)),
        (f.compare, sopc("s_cmp_gt_u32", 11, 13)),
        (f.body, sopp("s_cbranch_scc1", 0)),
        (f.body, sop1("s_mov_b32", 28, 10)),
        (f.release, sopp("s_nop", 0)),
        (f.release + 1, sopp("s_sendmsg", 7)),
    ];
    for (at, word) in cases {
        let mut bad = f.words.clone();
        bad[at] = word;
        assert_eq!(reason(&bad, &s), Some(WAIT_SEQUENCE), "word {at:#x} -> {word:#010x}");
    }
    for word in [
        sopk("s_setreg_b32", 1, 25 | (2 << 11)),
        sopk("s_setreg_b32", 10, 25 | (1 << 11)),
    ] {
        let mut bad = f.words.clone();
        bad[f.packer] = word;
        assert_eq!(reason(&bad, &s), Some(COLLISION_STATE));
    }
    let mut bypass = f.words.clone();
    bypass[0] = sopp("s_branch", 0);
    branch_to(&mut bypass, 0, f.body);
    assert_eq!(reason(&bypass, &s), Some(WAIT_SEQUENCE));
    branch_to(&mut bypass, 0, f.poll);
    assert_eq!(reason(&bypass, &s), Some(WAIT_SEQUENCE));
    let mut lost_wave = f.words.clone();
    lost_wave[0] = sop1("s_mov_b32", 1, 128);
    assert_eq!(reason(&lost_wave, &s), Some(WAIT_SEQUENCE));
    let mut hoisted = f.words.clone();
    hoisted[0] = sop1("s_mov_b32", 20, 239);
    hoisted[f.poll] = sop2("s_add_i32", 13, 20, 12);
    assert_eq!(reason(&hoisted, &s), Some(WAIT_SEQUENCE));
    let mut wrong_retry = f.words.clone();
    branch_to(&mut wrong_retry, f.body - 1, f.poll + 1);
    assert_eq!(reason(&wrong_retry, &s), Some(WAIT_SEQUENCE));
    for at in [0, f.body, f.release + 1] {
        let mut bad = f.words.clone();
        bad[at] = sop1("s_mov_b32", 30, 239);
        assert_eq!(reason(&bad, &s), Some(COLLISION_STATE));
    }
    let mut no_guard = f.words.clone();
    branch_to(&mut no_guard, f.guard, f.release);
    assert_eq!(reason(&no_guard, &s), Some(WAIT_SEQUENCE));
}

#[test]
fn pops_input_delivery_and_ordinary_shaders() {
    let ordinary = [sop1("s_mov_b32", 6, 255), 239, END];
    let base = native(&ordinary, &spec(0, 0, 0, false), false).unwrap();
    assert_eq!(
        base.spirv,
        super::super::translate(
            &crate::decode_program(&ordinary).unwrap(),
            &crate::analysis::analyze(&crate::decode_program(&ordinary).unwrap(), 0, 0),
            &spec(0, 0, 0, false)
        )
        .unwrap()
        .spirv
    );
    for loads in [
        0,
        RSRC2_LOAD_COLLISION_WAVEID,
        RSRC2_LOAD_INTRAWAVE_COLLISION,
        RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION,
    ] {
        assert_eq!(
            native(&ordinary, &spec(0, 0, loads, false), false).unwrap().spirv,
            base.spirv
        );
        let f = fixture(1, 10, true, false, &[]);
        let s = spec(0, 0, loads, true);
        if loads & RSRC2_LOAD_COLLISION_WAVEID != 0 {
            assert_eq!(native(&f.words, &s, false).unwrap().pops_delivery_mask, WAVE_DELIVERY);
        } else {
            assert_eq!(reason(&f.words, &s), Some(INPUT_UNAVAILABLE));
        }
        for enables in 0..4 {
            assert_eq!(
                check_delivery(WAVE_DELIVERY, enables << 2),
                if enables & 1 != 0 {
                    Ok(())
                } else {
                    Err(INPUT_UNAVAILABLE)
                }
            );
            assert_eq!(check_delivery(0, enables << 2), Ok(()));
        }
    }
    let off = spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, false);
    assert_eq!(
        reason(&fixture(1, 10, true, false, &[]).words, &off),
        Some(WAIT_SEQUENCE)
    );
    let on = spec(0, 0, 0, true);
    let module = rspirv::dr::load_words(&native(&ordinary, &on, false).unwrap().spirv).unwrap();
    let insts = &module.functions[0].blocks[0].instructions;
    assert_eq!(
        insts
            .iter()
            .filter(|i| i.class.opcode == Op::BeginInvocationInterlockEXT)
            .count(),
        1
    );
    assert_eq!(
        insts
            .iter()
            .filter(|i| i.class.opcode == Op::EndInvocationInterlockEXT)
            .count(),
        1
    );
}

#[test]
fn pops_use_tracks_register_pairs_and_overwrites() {
    let s = spec(
        0,
        0,
        RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION,
        false,
    );
    for words in [
        vec![sop1("s_mov_b32", 20, 1), END],
        vec![sop1("s_mov_b32", 20, 2), END],
        vec![sop1("s_mov_b64", 20, 0), END], // high half s1
        vec![sop1("s_movrels_b32", 20, 0), END],
        vec![0xe070_2000, 0x8000_0100, END], // buffer descriptor spans s0:s3
        vec![sopk("s_getreg_b32", 20, 25), END],
        vec![sopk("s_setreg_imm32_b32", 0, 25 | (2 << 11)), 7, END],
        vec![COMBINED_END],
        vec![sopp("s_sendmsg", 7), END],
    ] {
        assert_eq!(reason(&words, &s), Some(COLLISION_STATE), "{words:08x?}");
    }
    let overwrite = [
        sop1("s_mov_b32", 1, 128),
        sop1("s_mov_b32", 2, 128),
        sop1("s_mov_b64", 20, 0),
        END,
    ];
    assert!(native(&overwrite, &s, false).is_ok());
    let mut f = fixture(1, 10, false, false, &[sop1("s_mov_b32", 29, 2)]);
    assert_eq!(
        reason(
            &f.words,
            &Spec {
                pops_interlock: true,
                ..s.clone()
            }
        ),
        Some(COLLISION_STATE)
    );
    f.words[f.body] = sop1("s_mov_b32", 2, 128);
    assert!(native(
        &f.words,
        &Spec {
            pops_interlock: true,
            ..s.clone()
        },
        false
    )
    .is_ok());
    let read239 = [sop1("s_mov_b32", 20, 239), END];
    for stage in [Stage::Vertex, Stage::Compute] {
        assert_eq!(
            reason(&read239, &Spec { stage, ..s.clone() }),
            Some(EXITING_OUTSIDE_PIXEL)
        );
    }
    assert_eq!(reason(&read239, &s), Some(COLLISION_STATE));
    let ops = crate::decode_native_program(&[0xd581_0000, 239 << 18 | 256, END]).unwrap();
    // VOP3 V_MOV_B32 reads SRC0 alone. Test an inactive SRC2 field before translation.
    assert!(ops[0].base_name() == Some("v_mov_b32"));
    assert!(!reads_exit(&ops[0]));
}

#[test]
fn pops_requires_completed_accesses_and_native_memory_visibility() {
    let s = spec(4, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    let store = [0xe070_2000, 0x8000_0100];
    let load = [0xe050_2000, 0x8000_0100];
    let f = fixture(5, 10, false, false, &store);
    let code = crate::decode_native_program(&f.words).unwrap();
    assert_eq!(prepare(&code, &s).unwrap_err(), WAIT_SEQUENCE);
    let protected = [
        load[0],
        load[1],
        store[0],
        store[1],
        sopk("s_waitcnt_vscnt", u32::from(OP_NULL), 0),
        sopp("s_waitcnt", 0),
    ];
    let f = fixture(5, 10, false, false, &protected);
    let code = crate::decode_native_program(&f.words).unwrap();
    assert!(prepare(&code, &s).unwrap().unwrap().uses_memory());
    assert_eq!(reason(&fixture(5, 10, true, false, &store).words, &s), None);
    assert_eq!(native(&f.words, &s, false).err().as_deref(), Some(MEMORY_UNOFFERED));
    let mut s = s;
    let plan = crate::analysis::analyze(&code, s.user_sgprs, s.user_base);
    s.resources = plan
        .resources
        .iter()
        .map(|_| super::super::ResSpec::Buffer { format: 0, dst_sel: 0 })
        .collect();
    let out = native(&f.words, &s, true).unwrap();
    let module = rspirv::dr::load_words(&out.spirv).unwrap();
    assert!(module
        .memory_model
        .unwrap()
        .operands
        .contains(&Operand::MemoryModel(spirv::MemoryModel::Vulkan)));
    let ops: Vec<_> = module.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .map(|i| i.class.opcode)
        .collect();
    let begin = ops
        .iter()
        .position(|&op| op == Op::BeginInvocationInterlockEXT)
        .unwrap();
    let end = ops.iter().position(|&op| op == Op::EndInvocationInterlockEXT).unwrap();
    assert_eq!(ops[begin + 1], Op::MemoryBarrier);
    assert_eq!(ops[end - 1], Op::MemoryBarrier);
    assert!(ops[begin + 2..end - 1].contains(&Op::Store));
    let flagged: Vec<_> = module.functions[0]
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter(|i| {
            i.operands.iter().any(|op| {
            matches!(op, Operand::MemoryAccess(flags) if flags.contains(spirv::MemoryAccess::NON_PRIVATE_POINTER))
        })
        })
        .map(|i| i.class.opcode)
        .collect();
    assert!(flagged.contains(&Op::Load));
    assert!(flagged.contains(&Op::Store));
}

#[test]
fn pops_native_extent_uses_instruction_boundaries_and_forward_targets() {
    let literal = sop1("s_mov_b32", 3, 255);
    for end in [END, COMBINED_END] {
        let insts = crate::decode_native_program(&[literal, end, end, 0xffff_ffff]).unwrap();
        assert_eq!(insts.len(), 2);
        assert_eq!(insts.last().unwrap().pc, 8);
        let insts = crate::decode_native_program(&[sopp("s_branch", 1), end, literal, end, end, 0xffff_ffff]).unwrap();
        assert_eq!(insts.last().unwrap().pc, 16);
    }
    assert!(crate::decode_program(&[COMBINED_END, 0xffff_ffff]).is_err());
}

#[test]
fn pops_replay_checks_message_and_stage_without_a_complete_region() {
    for name in ["s_sendmsg", "s_sendmsghalt"] {
        for simm16 in 0..=u16::MAX {
            let words = [sopp(name, simm16), END];
            let code = crate::decode_native_program(&words).unwrap();
            let mut rows = Vec::new();
            instruction_checks(&code, true, |row| rows.push(row));
            let rejected = simm16 & 15 == 7 && (simm16 != 7 || name == "s_sendmsghalt");
            assert_eq!(rows, [Visit::exact(BAD_MESSAGE, 0, Some(!rejected), "-")]);
            let scene = spec(0, 0, 0, false);
            assert_eq!(prepare(&code, &scene).err().as_deref() == Some(BAD_MESSAGE.refusal), rejected);
        }
    }
    let scene = spec(0, 0, 0, false);
    for (name, immediate, branch) in [
        ("s_sendmsg", 6, "pops.message.pass"),
        ("s_sendmsg", 7, "pops.message.pass"),
        ("s_sendmsg", 0x17, "pops.message.fail"),
        ("s_sendmsghalt", 7, "pops.message.fail"),
    ] {
        let (_, reached) = sealed_prepare(&[sopp(name, immediate), END], &scene);
        assert!(reached.contains(&branch));
    }
    let fixture = fixture(1, 10, true, false, &[]);
    let code = crate::decode_native_program(&fixture.words).unwrap();
    let mut scene = spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    for stage in [Stage::Vertex, Stage::Compute, Stage::Fragment] {
        scene.stage = stage;
        let fragment = stage == Stage::Fragment;
        let mut rows = Vec::new();
        instruction_checks(&code, fragment, |row| rows.push(row));
        assert!(rows.iter().any(|row| row.site == OUTSIDE_PIXEL && row.verdict == Verdict::Exact(fragment)));
        assert_eq!(prepare(&code, &scene).err().as_deref() == Some(EXITING_OUTSIDE_PIXEL), !fragment);
        let (_, reached) = sealed_prepare(&fixture.words, &scene);
        assert!(reached.contains(&if fragment { "pops.exit_operand.pass" } else { "pops.exit_operand.fail" }));
    }
}

#[test]
fn pops_replay_protocol_visits_native_positive_and_negative_fixtures() {
    let scene = spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    let fixture = fixture(1, 10, false, false, &[sop1("s_mov_b32", 29, 132)]);
    let visits = |words: &[u32], scene: &Spec| {
        let code = crate::decode_native_program(words).unwrap();
        let mut rows = Vec::new();
        observe_prepare(&code, scene, |visit| rows.push(visit));
        rows
    };
    let control = visits(&fixture.words, &scene);
    assert!(reason(&fixture.words, &scene).is_none());
    let (_, branches) = sealed_prepare(&fixture.words, &scene);
    let check = |words: &[u32], scene: &Spec, site: &Site, pass: &str, fail: &str| {
        assert!(control.iter().any(|row| row.site == site && row.verdict == Verdict::Exact(true)), "{site:?}");
        assert!(branches.contains(&pass), "{branches:?}");
        assert_eq!(reason(words, scene), Some(site.refusal));
        let rows = visits(words, scene);
        assert!(rows.iter().any(|row| row.site == site && row.verdict == Verdict::Exact(false)), "{rows:?}");
        let (_, reached) = sealed_prepare(words, scene);
        assert!(reached.contains(&fail), "expected {fail} in {reached:?}");
    };

    let mut no_wait = fixture.words.clone();
    no_wait[fixture.compare] = sopc("s_cmp_lt_i32", 11, 13);
    check(&no_wait, &scene, WAIT_SHAPE, "pops.wait_shape.pass", "pops.wait_shape.fail");
    let mut no_release = fixture.words.clone();
    no_release[fixture.release] = sopp("s_nop", 0);
    check(&no_release, &scene, NO_RELEASE, "pops.release_present.pass", "pops.release_present.fail");
    let mut extra_release = fixture.words.clone();
    extra_release[fixture.release + 1] = sopp("s_sendmsg", 7);
    check(&extra_release, &scene, RELEASE_SHAPE, "pops.release_shape.pass", "pops.release_shape.fail");
    let mut indirect = fixture.words.clone();
    indirect[0] = sopp("s_branch", 0);
    branch_to(&mut indirect, 0, fixture.body);
    check(&indirect, &scene, FORWARD_FLOW, "pops.forward_edge.pass", "pops.forward_edge.fail");
    let mut live = fixture.words.clone();
    live[0] = sop1("s_mov_b32", 1, 128);
    check(&live, &scene, INITIALIZED_WAVE, "pops.initialized_wave.pass", "pops.initialized_wave.fail");
    let mut stray = fixture.words.clone();
    stray[fixture.body] = sop1("s_mov_b32", 28, 239);
    check(&stray, &scene, STRAY_POP, "pops.stray_instruction.pass", "pops.stray_instruction.fail");

    let mut mode = scene.clone();
    mode.pops_interlock = false;
    check(&fixture.words, &mode, NO_INTERLOCK, "pops.interlock_offer.pass", "pops.interlock_offer.fail");
    mode = scene.clone();
    mode.force_dispatcher = true;
    check(&fixture.words, &mode, DIRECT_FLOW, "pops.direct_flow.pass", "pops.direct_flow.fail");
    // Disable the wave's source proof but keep the packet and wait intact.
    mode = scene.clone();
    mode.cs_rsrc2 = 0;
    check(&fixture.words, &mode, NO_WAVE_SLOT, "pops.wave_slot_present.pass", "pops.wave_slot_present.fail");

    for imm in [0, 1, 0x101, u16::MAX] {
        let mut combined = fixture.words.clone();
        combined[fixture.release] = sopp("s_endpgm_ordered_ps_done", imm);
        combined.truncate(fixture.release + 1);
        if imm == 0 {
            assert!(reason(&combined, &scene).is_none());
            assert!(visits(&combined, &scene).iter().any(|row| row.site == RELEASE_IMMEDIATE && row.verdict == Verdict::Exact(true)));
        } else {
            check(&combined, &scene, RELEASE_IMMEDIATE, "pops.release_immediate.pass", "pops.release_immediate.fail");
        }
    }
}

#[test]
fn pops_shared_predicates_have_native_witnesses() {
    let scene = spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    let valid = fixture(1, 10, false, false, &[sop1("s_mov_b32", 29, 132)]);
    let evaluate = |words: &[u32], scene: &Spec, expected: Option<&str>, branches: &[&str]| {
        let (result, actual) = sealed_prepare(words, scene);
        assert_eq!(result.err().as_deref(), expected, "{words:x?}");
        for branch in branches {
            assert!(actual.contains(branch), "expected {branch} in {actual:?}");
        }
    };
    let before = native(&valid.words, &scene, true).unwrap().spirv;
    evaluate(&valid.words, &scene, None, &["pops.protocol_stage.pass", "pops.protocol.pass", "pops.protocol_start.pass", "pops.boundary_edges.pass", "pops.end_phase.pass", "pops.next_edge.pass"]);
    assert_eq!(native(&valid.words, &scene, true).unwrap().spirv, before);
    let mut valid_join = valid.words.clone();
    // Both edges reach END with the interlock closed. EXECZ leaves the
    // removed poll's SCC scratch out of the branch condition.
    valid_join[valid.release + 1] = sopp("s_cbranch_execz", 0);
    evaluate(&valid_join, &scene, None, &["pops.join_phase.pass"]);

    let packer = [sopk("s_setreg_b32", 10, 25 | (2 << 11)), END];
    evaluate(&packer, &Spec { stage: Stage::Vertex, ..scene.clone() }, Some(COLLISION_STATE), &["pops.protocol_stage.fail"]);
    evaluate(&packer, &scene, Some(COLLISION_STATE), &["pops.protocol.fail"]);
    let mut no_guard = valid.words.clone();
    no_guard[valid.start] = sopp("s_nop", 0);
    evaluate(&no_guard, &scene, Some(WAIT_SEQUENCE), &["pops.protocol_start.fail"]);

    let indirect = sop1("s_setpc_b64", 0, 20);


    let mut bad_successor = valid.words.clone();
    bad_successor[0] = indirect;
    evaluate(&bad_successor, &scene, Some(WAIT_SEQUENCE), &["pops.boundary_edges.fail"]);

    let mut trap = valid.words.clone();
    trap[valid.body] = sopp("s_trap", 0);
    evaluate(&trap, &scene, None, &["pops.early_termination.pass"]);
    evaluate(&trap, &Spec { cs_rsrc2: scene.cs_rsrc2 | super::super::RSRC2_TRAP_PRESENT, ..scene.clone() }, Some(WAIT_SEQUENCE), &["pops.early_termination.fail"]);
    let pending = fixture(1, 10, false, false, &[0xe070_2000, 0x8000_0100]);
    evaluate(&pending.words, &scene, Some(WAIT_SEQUENCE), &["pops.release_phase.fail"]);
    let cross_lane = fixture(1, 10, false, false, &[0xd760_0004, 0x0001_3f11]);
    evaluate(&cross_lane.words, &scene, Some(WAIT_SEQUENCE), &["pops.no_cross_lane.fail"]);

    let mut premature_end = vec![sopp("s_cbranch_scc1", 1), END];
    premature_end.extend_from_slice(&valid.words);
    evaluate(&premature_end, &scene, Some(WAIT_SEQUENCE), &["pops.end_phase.fail"]);
    evaluate(&valid.words[..valid.words.len() - 1], &scene, Some(WAIT_SEQUENCE), &["pops.next_edge.fail"]);
    // Keep the prefix so fallthrough enters the poll by normal flow.
    // A branch inserted in place of the prefix creates an edge into the
    // removed poll and fails FORWARD_FLOW before the join is checked.
    // The taken edge here reaches release in phase 0, while fallthrough
    // reaches it through the ordered body in phase 1.
    let mut conflicting_join = vec![sopp("s_cbranch_scc1", 0)];
    conflicting_join.extend_from_slice(&valid.words);
    branch_to(&mut conflicting_join, 0, valid.release + 1);
    evaluate(&conflicting_join, &scene, Some(WAIT_SEQUENCE), &["pops.join_phase.fail"]);
}

fn varied_input(check: &'static str, class: &'static str) -> crate::seal::Input {
    use crate::seal::{Input, Occurrence, Provenance, RowKey, Run};

    Input {
        row: RowKey { family: "wiftrans", owner: "pops fixture", check, part: "0", prerequisite: "native POPS inputs" },
        scenario: "pixel",
        class,
        occurrence: Occurrence { command: 0, version: 0, generation: 0 },
        run: Run::Fixture,
        provenance: Provenance::Varied { domain: "native pixel register domain", representative: class, preserved: "the shader's other operands" },
        device_offer: 0,
        specialization: "pixel POPS",
    }
}

fn sealed_prepare(words: &[u32], scene: &Spec) -> (Result<u32, String>, Vec<&'static str>) {
    use crate::seal::{On, WitnessBatch};
    let code = crate::decode_native_program(words).unwrap();
    let mut batch = WitnessBatch::default();
    let result = {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || varied_input("pops.prepare", "decoded-shader"));
        delivery_mask_evaluated(&mut evaluation, &code, scene)
    };
    assert_eq!(result, delivery_mask(&code, scene));
    (result, batch.events().map(|(event, _, _)| event.branch()).collect())
}

#[test]
fn pops_collision_slot_range_is_one_sided() {
    use crate::seal::{On, Outcome, WitnessBatch};

    let ordinary = crate::decode_native_program(&[END]).unwrap();
    let ordered = crate::decode_native_program(&[COMBINED_END]).unwrap();
    for wave64 in [false, true] {
        for count in 0..64 {
            for loads in [0, RSRC2_LOAD_COLLISION_WAVEID, RSRC2_LOAD_INTRAWAVE_COLLISION,
                RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION] {
                let scene = Spec { wave64, ..spec(count.min(32), 0, loads, true) };
                let (wave, quad) = ps_collision_sgprs(&scene);
                assert!(wave.into_iter().chain(quad).all(|slot| slot <= 34));
                for (code, reaches) in [(&ordinary, loads != 0), (&ordered, true)] {
                    let mut batch = WitnessBatch::default();
                    {
                        let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
                            varied_input("site.c46f020341c4.1", "packed-collision-inputs")
                        });
                        assert_eq!(delivery_mask_evaluated(&mut evaluation, code, &scene), delivery_mask(code, &scene));
                    }
                    assert_eq!(batch.events().filter(|(event, _, _)| event.predicate() == "pops.collision_range").map(|(event, _, _)| (event.branch(), event.outcome())).collect::<Vec<_>>(),
                        if reaches { vec![("pops.collision_range.pass", Outcome::Pass)] } else { vec![] });
                }
            }
        }
    }
}

#[test]
fn pops_delivery_consumes_the_native_pass_and_fail_arms() {
    use crate::seal::{On, Outcome, WitnessBatch};

    for enables in 0..4u32 {
        for other_bits in [0, u32::MAX & !(3 << 2)] {
            let control = enables << 2 | other_bits;
            let (class, branch, outcome, expected) = if control & WAVE_DELIVERY != 0 {
                ("enabled", "draw.program.pixel_interlock_delivery.delivered", Outcome::Pass, Ok(()))
            } else {
                ("disabled", "draw.program.pixel_interlock_delivery.unavailable", Outcome::Fail, Err(INPUT_UNAVAILABLE))
            };
            let mut batch = WitnessBatch::default();
            {
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || varied_input(DELIVERY.id, class));
                assert_eq!(check_delivery_evaluated(&mut evaluation, WAVE_DELIVERY, control), expected);
            }
            assert_eq!(check_delivery(WAVE_DELIVERY, control), expected);
            assert_eq!(batch.events().map(|(event, _, _)| (event.branch(), event.outcome())).collect::<Vec<_>>(), [(branch, outcome)]);
        }
    }
    assert_eq!(check_delivery(0, 0), Ok(()));
}

#[test]
fn pops_one_sided_protocol_domain_has_native_witnesses() {
    let loads = RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION;
    let check = |words: &[u32], spec: &Spec, expected: &[&str]| {
        let required = if expected.len() == 1 { 0 } else { WAVE_DELIVERY };
        let (result, reached) = sealed_prepare(words, spec);
        assert_eq!(result, Ok(required));
        assert!(expected.iter().all(|branch| reached.contains(branch)), "{reached:?}");
    };

    // The only entry into the body is the removed poll. Cover both overlap
    // guard shapes, both releases, and a straight path versus a phase-equal join.
    for wave64 in [false, true] {
        let scene = Spec { wave64, ..spec(0, 0, loads, true) };
        check(&[sop1("s_mov_b32", 20, 130), END], &scene, &["pops.valid_use.pass"]);
        for combined in [false, true] {
            for inverted in [false, true] {
                let body = [sop1("s_mov_b32", 29, 132), sopp("s_cbranch_execz", 1), sopp("s_nop", 0)];
                for body in [&body[..1], &body[..]] {
                    let f = fixture(1, 10, combined, inverted, body);
                    check(&f.words, &scene, &["pops.valid_use.pass", "pops.start_phase.pass", "pops.completed.pass"]);
                }
            }
        }
    }
}

#[test]
fn pops_interlock_marking_witnesses_every_boundary_state() {
    use super::super::what_if::pops_checks::{self, INTERLOCK_COMPLETE, INTERLOCK_ORDER};
    use crate::seal::{On, Outcome, WitnessBatch};
    use rspirv::binary::Assemble;

    // Vulkan Fragment Operations: the two operations "define a section of a
    // fragment shader which imposes additional ordering constraints".
    // Native marker input has three reachable scan phases. Other SPIR-V
    // operations never advance them; B and E distinguish every transition.
    let b = Op::BeginInvocationInterlockEXT;
    let e = Op::EndInvocationInterlockEXT;
    let sequences: &[(&[Op], &[bool], Option<bool>)] = &[
        (&[], &[], Some(false)),
        (&[b], &[true], Some(false)),
        (&[b, e], &[true, true], Some(true)),
        (&[e], &[false], None),
        (&[b, b], &[true, false], None),
        (&[b, e, b], &[true, true, false], None),
        (&[b, e, e], &[true, true, false], None),
    ];
    for &(ops, order, complete) in sequences {
        let mut builder = rspirv::dr::Builder::new();
        let void = builder.type_void();
        let ty = builder.type_function(void, []);
        builder.begin_function(void, None, spirv::FunctionControl::NONE, ty).unwrap();
        builder.begin_block(None).unwrap();
        for &op in ops {
            if op == b {
                builder.begin_invocation_interlock_ext().unwrap();
            } else {
                builder.end_invocation_interlock_ext().unwrap();
            }
        }
        builder.ret().unwrap();
        builder.end_function().unwrap();
        let mut native = builder.module();
        let mut replay = native.clone();
        let before = mark_ordered_accesses(&mut native, &mut Observer::<false, _>(|_| {}));
        let mut batch = WitnessBatch::default();
        let observed = {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || varied_input("pops.interlock", "emitted-module"));
            mark_ordered_evaluated(&mut evaluation, &mut replay, &mut Observer::<false, _>(|_| {}))
        };
        assert_eq!(observed, before);
        assert_eq!(observed.is_ok(), complete == Some(true));
        assert_eq!(native.assemble(), replay.assemble());
        let results = |predicate, pass_branch, fail_branch| batch.events().filter_map(move |(event, _, _)| {
            if event.predicate() != predicate { return None; }
            let pass = event.outcome() == Outcome::Pass;
            assert_eq!(event.branch(), if pass { pass_branch } else { fail_branch });
            Some(pass)
        }).collect::<Vec<_>>();
        assert_eq!(results("pops.interlock_order", "pops.interlock_order.pass", "pops.interlock_order.fail"), order);
        assert_eq!(results("pops.interlock_complete", "pops.interlock_complete.pass", "pops.interlock_complete.fail"), complete.into_iter().collect::<Vec<_>>());
    }

    // The emitter itself reaches both guards using an admitted ordered buffer
    // store, whose memory flag is applied in the same pass as before.
    let f = fixture(5, 10, true, false, &[0xe070_2000, 0x8000_0100]);
    let mut scene = spec(4, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    let code = crate::decode_native_program(&f.words).unwrap();
    let plan = crate::analysis::analyze_native(&code, 4, 0, &Default::default());
    scene.resources = plan.resources.iter().map(|_| super::super::ResSpec::Buffer {
        format: 0, dst_sel: 0,
    }).collect();
    let mut rows = Vec::new();
    let output = pops_checks::translate(&code, &plan, &scene, SgFrame::Exact32, 32, true, |row| rows.push(row)).unwrap();
    let baseline = translate_for_stage(&code, &plan, &scene, SgFrame::Exact32, 32, true).unwrap();
    assert_eq!(output.spirv, baseline.spirv);
    assert_eq!(output.warnings, baseline.warnings);
    assert_eq!(rows.iter().filter(|row| row.site == INTERLOCK_ORDER).count(), 2);
    assert_eq!(rows.iter().filter(|row| row.site == INTERLOCK_COMPLETE).count(), 1);
}


#[test]
fn pops_admission_visits_input_delivery_and_overlap_guard_classes() {
    use super::super::{RSRC2_LOAD_COLLISION_WAVEID as WAVE, RSRC2_LOAD_INTRAWAVE_COLLISION as QUAD};

    let visits = |words: &[u32], scene: &Spec| {
        let code = crate::decode_native_program(words).unwrap();
        let result = delivery_mask(&code, scene);
        let mut rows = Vec::new();
        assert_eq!(observe_prepare(&code, scene, |row| rows.push(row)), result.ok());
        rows
    };
    let native = |rows: &[Visit], site| {
        rows.iter().find_map(|row| {
            if row.site == site && let Verdict::Exact(pass) = row.verdict {
                Some(pass)
            } else {
                None
            }
        }).unwrap_or_else(|| panic!("missing native visit for {site:?} in {rows:?}"))
    };
    // Mesa gfx103 SPI_SHADER_PGM_RSRC2_PS has 5 low count bits, one
    // high bit, and two independent collision enable bits. At count <=
    // 32 and base s0, with the one packed system word, the last slot is
    // at most s34 (§3.12.2). Stages other than PS have neither slot.
    for wave64 in [false, true] {
        for stage in [Stage::Vertex, Stage::Compute, Stage::Fragment] {
            for count in 0..64 {
                for loads in [0, WAVE, QUAD, WAVE | QUAD] {
                    let scene = Spec { wave64, stage, ..spec(count.min(32), 0, loads, true) };
                    let rows = visits(&[COMBINED_END], &scene);
                    assert_eq!(native(&rows, NON_FRAGMENT), stage == Stage::Fragment);
                }
            }
        }

        let scene = Spec { wave64, ..spec(0, 0, WAVE, true) };
        let raw = [sop1("s_mov_b32", 20, 128)];
        let bit = fixture(1, 10, false, false, &raw);
        assert!(native(&visits(&bit.words, &scene), NO_START));
        let mut bit0 = bit.clone();
        bit0.words[bit0.start] = sopc("s_bitcmp0_b32", 1, 159);
        bit0.words[bit0.guard] = sopp("s_cbranch_scc1", bit0.words[bit0.guard] as u16);
        assert!(native(&visits(&bit0.words, &scene), NO_START));

        let mask = fixture(1, 10, false, true, &raw);
        let mut reverse = mask.clone();
        reverse.words[reverse.start] = sop2("s_and_b32", 10, 255, 1);
        assert!(native(&visits(&mask.words, &scene), NO_START));
        assert!(native(&visits(&reverse.words, &scene), NO_START));
        for (name, literal) in [("s_bfe_u32", 0x1_001f), ("s_lshr_b32", 31)] {
            let mut guard = mask.clone();
            guard.words[guard.start] = sop2(name, 10, 1, 255);
            guard.words[guard.start + 1] = literal;
            assert!(native(&visits(&guard.words, &scene), NO_START));
        }

        let packer = sopk("s_setreg_b32", 10, 25 | (2 << 11));
        let poll = sop1("s_mov_b32", 10, 239);
        let guard = sopc("s_bitcmp1_b32", 1, 159);
        for (words, protocol, start) in [
            (vec![COMBINED_END], false, None),
            (vec![packer, END], false, None),
            (vec![poll, END], false, None),
            (vec![guard, COMBINED_END], true, Some(true)),
            (vec![packer, poll, END], true, Some(false)),
            (vec![guard, packer, poll, END], true, Some(true)),
        ] {
            let rows = visits(&words, &scene);
            assert_eq!(native(&rows, NO_PROTOCOL), protocol);
            if let Some(pass) = start {
                assert_eq!(native(&rows, NO_START), pass);
            } else {
                assert!(rows.iter().all(|row| row.site != NO_START));
            }
        }
    }
}

#[test]
fn pops_boundary_counters_and_lane_operand_classes() {
    use crate::tables::{DS, VOP1, VOP3};

    let check = |f: &Fixture, scene: &Spec, site: &Site, pass: bool| {
        let code = crate::decode_native_program(&f.words).unwrap();
        let mut reached = false;
        observe_prepare(&code, scene, |row| {
            if row.site == site {
                reached |= row.verdict == Verdict::Exact(pass);
            }
        });
        assert!(reached, "{site:?} pass={pass} {:x?}", f.words);
    };
    // The release test depends on three outstanding counter bits and the
    // selected release form. Those bits are set by native decoded accesses.
    let issues = [
        [0xe050_2000, 0x8000_0100], // VM, buffer_load_dword
        [0xe070_2000, 0x8000_0100], // VS, buffer_store_dword
        [0xf400_020a, u32::from(OP_NULL) << 25], // LGKM, s_load_dword from s[20:21]
    ];
    let vector = |src| 0x7e00_0000 | 20 << 17 | op(VOP1, "v_mov_b32") << 9 | src;
    for wave64 in [false, true] {
        let scene = Spec { wave64, ..spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, true) };
        for mask in 0..8 {
            let body = issues.iter().enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0).flat_map(|(_, words)| *words).collect::<Vec<_>>();
            for combined in [false, true] {
                let f = fixture(1, 10, combined, false, &body);
                check(&f, &scene, RELEASE_PHASE, combined || mask == 0);
            }
        }

        // cross_lane reads the decoded DPP class or the base opcode. All
        // remaining source fields in these forms have no bearing on it.
        // Sweep the distinct source encodings and extension forms for VOP1.
        for (src, ext, cross) in [
            (128, None, false), (20, None, false), (276, None, false),
            (255, Some(0), false), (249, Some(0x0006_0614), false),
            (249, Some(0x0086_0614), false),
            (233, Some(0xfac68814), true), (234, Some(0xfac68814), true),
            (250, Some(0xff00_e414), true),
        ] {
            let mut body = vec![vector(src)];
            body.extend(ext);
            check(&fixture(1, 10, true, false, &body), &scene, NO_CROSS_LANE, !cross);
        }
        let forms = [
            vec![0x7e00_0000 | 20 << 17 | op(VOP1, "v_readfirstlane_b32") << 9 | 276],
            vec![0xd400_0000 | op(VOP3, "v_readlane_b32_e64") << 16 | 20, 276 | 128 << 9],
            vec![0xd400_0000 | op(VOP3, "v_permlane16_b32") << 16 | 20, 276 | 20 << 9 | 21 << 18],
            vec![0xd400_0000 | op(VOP3, "v_permlanex16_b32") << 16 | 20, 276 | 20 << 9 | 21 << 18],
            vec![0xd800_0000 | op(DS, "ds_swizzle_b32") << 18, 20 << 24 | 21],
            vec![0xd800_0000 | op(DS, "ds_permute_b32") << 18, 20 << 24 | 21 << 8 | 22],
            vec![0xd800_0000 | op(DS, "ds_bpermute_b32") << 18, 20 << 24 | 21 << 8 | 22],
        ];
        for body in forms {
            check(&fixture(1, 10, true, false, &body), &scene, NO_CROSS_LANE, false);
        }

        for (word, pass) in [
            (sop1("s_mov_b32", 29, 128), true),
            (sop1("s_mov_b32", 29, 20), true),
            (sop1("s_mov_b32", 29, 1), false),
            (sop1("s_mov_b32", 29, 11), false),
            (sop1("s_mov_b64", 28, 0), false),
            (sop1("s_mov_b64", 28, 10), false),
            (sop1("s_mov_b64", 28, 20), true),
            (sop1("s_movrels_b32", 29, 20), false),
        ] {
            let f = fixture(1, 10, true, false, &[word]);
            let code = crate::decode_native_program(&f.words).unwrap();
            let mut result = None;
            observe_prepare(&code, &scene, |row| {
                if row.site == LIVE_READ && row.operand == Some((4 * f.body) as u64) {
                    result = row.verdict.exact_result();
                }
            });
            assert_eq!(result, Some(pass), "{word:#x}");
        }
    }
}


#[test]
fn pops_early_termination_and_successor_classes_use_reached_native_checks() {
    let scene = spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    let pass_at = |words: &[u32], scene: &Spec, site, pc| {
        let code = crate::decode_native_program(words).unwrap();
        let mut result = None;
        observe_prepare(&code, scene, |row| {
            if row.site == site && row.operand == Some(pc) {
                if let Verdict::Exact(pass) = row.verdict {
                    result = Some(pass);
                }
            }
        });
        result
    };
    for wave64 in [false, true] {
        for enabled in [false, true] {
            for trap in [false, true] {
                let mut scene = Spec { wave64, ..scene.clone() };
                let words = if trap {
                    if enabled { scene.cs_rsrc2 |= super::super::RSRC2_TRAP_PRESENT; }
                    vec![sopp("s_trap", 0)]
                } else {
                    // EXP NULL, VM is bit 12 (AMD RDNA2 ISA Table 106).
                    vec![0xf800_0090 | (u32::from(enabled) << 12), 0]
                };
                let f = fixture(1, 10, false, false, &words);
                let prefix = [words.as_slice(), f.words.as_slice()].concat();
                assert_eq!(pass_at(&prefix, &scene, VM_OR_TRAP, 0), Some(!enabled));
                assert_eq!(pass_at(&f.words, &scene, VM_OR_TRAP, (f.body * 4) as u64), Some(!enabled));

                let mut after = fixture(1, 10, false, false, &[]);
                let at = after.release + 1;
                after.words.splice(at..at + 1, words);
                assert_eq!(pass_at(&after.words, &scene, VM_OR_TRAP, (at * 4) as u64), Some(true));
            }
        }
    }

    let indirect = sop1("s_setpc_b64", 0, 20);
    assert_eq!(pass_at(&[indirect, END], &scene, READ_SUCCESSOR, 0), Some(false));
    let overwrite = sop1("s_mov_b32", 1, 128);
    assert_eq!(pass_at(&[overwrite, indirect, END], &scene, READ_SUCCESSOR, 4), Some(true));
    let mut f = fixture(1, 10, false, false, &[sopp("s_nop", 0)]);
    f.words[0] = sopp("s_branch", 0x7fff);
    assert_eq!(pass_at(&f.words, &scene, SUCCESSORS, 0), Some(false));
    f.words[0] = sopp("s_branch", 0);
    branch_to(&mut f.words, 0, f.release);
    assert_eq!(pass_at(&f.words, &scene, RELEASE_PHASE, (f.release * 4) as u64), Some(false));

}

#[test]
fn strict_alu_guards_pass_for_all_prepared_pops_classes() {
    use super::super::alu;
    use wave_checks::{ORDERED_MESSAGE, PACKER_MODE, witnesses::Audit};

    // RDNA2 ISA §13.1.2 SOPK: OP[27:23] and SIMM16; the HWREG
    // selector is SIMM16[5:0] for each of the three register opcodes.
    // Upper SIMM16 bits select field offset and width, not the register.
    for opcode in 0..32 {
        for selector in 0..64 {
            for upper in [0, 1 << 6, 1 << 11, 0xffc0] {
                let word = 0xb000_0000 | opcode << 23 | upper | selector;
                let i = crate::decode(&[word, 0], 0).unwrap();
                if i.enc != Enc::Sopk { continue; }
                let packer = matches!(opcode, 0x12 | 0x13 | 0x15) && selector == 25;
                assert_eq!(is_packer(&i), packer, "{word:#x}");
                assert_eq!(alu::hwreg_allowed(true, &i), !packer);
                assert!(alu::hwreg_allowed(false, &i));
            }
        }
    }

    let mut audit = Audit::default();
    let mut witnessed = |words: &[u32], scene: &Spec| {
        let before = native(words, scene, true).unwrap();
        let code = crate::decode_native_program(words).unwrap();
        let mut rows = Vec::new();
        let _ = observe_prepare(&code, scene, |row| rows.push(row));
        for &row in &rows { audit.visit(row); }
        assert_eq!(native(words, scene, true).unwrap().spirv, before.spirv);
        rows
    };
    let mov = sopk("s_movk_i32", 29, 0x1234);
    let ordinary = spec(0, 0, 0, false);
    let rows = witnessed(&[mov, END], &ordinary);
    assert!(rows.iter().any(|r| r.site == PACKER_MODE && r.verdict.exact_result() == Some(true)));

    // Admitted with separate SENDMSG or combined END, with either of
    // the recognized loop forms. Include ordinary SOPK on both sides of
    // the removed poll, and exercise every stage on the ordinary route.
    for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
        let scene = Spec { stage, ..ordinary.clone() };
        witnessed(&[mov, END], &scene);
    }
    let scene = spec(0, 0, RSRC2_LOAD_COLLISION_WAVEID, true);
    for combined in [false, true] {
        for invert in [false, true] {
            let mut f = fixture(1, 10, combined, invert, &[mov]);
            f.words[0] = sopk("s_movk_i32", 30, 2);
            if !combined {
                f.words[f.release + 1] = sopk("s_movk_i32", 31, 3);
            }
            let rows = witnessed(&f.words, &scene);
            let at = |word| Some(4 * word as u64);
            assert!(rows.iter().any(|r| r.site == PACKER_MODE && r.operand == at(f.packer) && r.verdict == Verdict::NotApplicable("removed_pops_poll")));
            assert!(rows.iter().any(|r| r.site == PACKER_MODE && r.operand == at(f.body) && r.verdict.exact_result() == Some(true)));
            assert_eq!(rows.iter().any(|r| r.site == ORDERED_MESSAGE && r.operand == at(f.release) && r.verdict.exact_result() == Some(true)), !combined);

            let stray = [sopk("s_setreg_b32", 10, 25 | (2 << 11)), END];
            assert!(native(&stray, &scene, true).is_err());
            let code = crate::decode_native_program(&stray).unwrap();
            let _ = observe_prepare(&code, &scene, |r| {
                if r.site == PACKER_MODE {
                    assert_eq!(r.verdict, Verdict::Residual("pops_alu_prepare_refused"));
                }
            });
        }
    }
    audit.require_one_sided(&[ORDERED_MESSAGE, PACKER_MODE], true);
}
