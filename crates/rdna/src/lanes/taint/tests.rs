//! Fetched-bit taint and thread-id seeds, on decoded words.

use crate::analysis::{analyze, analyze_opts, analyze_seeded, fetched_bits, FetchedBits, Plan, ResKind, Seeds, FETCH_FLOW_UNFOLLOWED};
use crate::{decode_program, Enc, Ext, Inst};

fn op_of(enc: Enc, name: &str) -> u32 {
    let n = if enc == Enc::Vop3 { 1024 } else { 256 };
    (0..n).find(|&op| Inst { enc, op, pc: 0, len: 1, w0: 0, w1: 0, lit: None, ext: Ext::None, nsa: [0; 12] }.base_name() == Some(name)).unwrap_or_else(|| panic!("no {name}")) as u32
}
const fn c(n: u32) -> u32 {
    128 + n
}
const fn v(n: u32) -> u32 {
    256 + n
}
fn vop2(name: &str, vdst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![op_of(Enc::Vop2, name) << 25 | vdst << 17 | vsrc1 << 9 | src0]
}
fn vop1(name: &str, vdst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | vdst << 17 | op_of(Enc::Vop1, name) << 9 | src0]
}
fn vopc(name: &str, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![0x7C00_0000 | op_of(Enc::Vopc, name) << 17 | vsrc1 << 9 | src0]
}
fn vop3(name: &str, vdst: u32, s: [u32; 3]) -> Vec<u32> {
    vec![0xD400_0000 | op_of(Enc::Vop3, name) << 16 | vdst, s[0] | s[1] << 9 | s[2] << 18]
}
fn sop1(name: &str, sdst: u32, ssrc: u32) -> Vec<u32> {
    vec![0xBE80_0000 | sdst << 16 | op_of(Enc::Sop1, name) << 8 | ssrc]
}
fn sop2(name: &str, sdst: u32, s0: u32, s1: u32) -> Vec<u32> {
    vec![0x8000_0000 | op_of(Enc::Sop2, name) << 23 | sdst << 16 | s1 << 8 | s0]
}
fn sopc(name: &str, s0: u32, s1: u32) -> Vec<u32> {
    vec![0xBF00_0000 | op_of(Enc::Sopc, name) << 16 | s1 << 8 | s0]
}
fn sopp(name: &str, simm: i32) -> Vec<u32> {
    vec![0xBF80_0000 | op_of(Enc::Sopp, name) << 16 | (simm as u32 & 0xFFFF)]
}
const END: u32 = 0xBF81_0000;
const EXEC: u32 = 126;
const VCC: u32 = 106;
/// An image instruction of the program's one resource: `dmask`, 2D, address VGPR `addr`, data VGPR `dst`.
fn image(name: &str, dmask: u32, addr: u32, dst: u32) -> Vec<u32> {
    let op = op_of(Enc::Mimg, name);
    vec![0xF000_0000 | (op & 0x7F) << 18 | (op >> 7) & 1 | dmask << 8 | 1 << 3, addr | dst << 8]
}
/// Export of VGPR `r` (enable bit 0 only).
fn exp(r: u32) -> Vec<u32> {
    vec![0xF800_0000 | 1, r]
}
fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
    parts.iter().flatten().copied().collect()
}
fn plan_of(code: &[Inst]) -> Plan {
    let mut plan = Plan::default();
    for i in code.iter().filter(|i| i.enc == Enc::Mimg) {
        plan.inst_res.insert(i.pc, (0, None));
    }
    plan
}
fn fetched(parts: &[Vec<u32>]) -> Result<FetchedBits, &'static str> {
    let code = decode_program(&cat(parts)).unwrap();
    let plan = plan_of(&code);
    fetched_bits(&code, 0, 0, &plan.inst_res, 0)
}
fn bits0(parts: &[Vec<u32>]) -> u32 {
    fetched(parts).unwrap().bits[0]
}
fn load(dst: u32) -> Vec<u32> {
    image("image_load", 1, 0, dst)
}
fn end() -> Vec<u32> {
    vec![END]
}

/// A mask with a constant keeps only the bit it names (RDNA2 ISA, V_AND_B32 `D = S0 & S1`), then a compare makes a mask: bit 2.
#[test]
fn an_and_with_a_constant_then_a_compare_depends_on_that_bit() {
    // v_and_b32 v2, 4, v1; v_cmp_eq_u32 vcc, 0, v2.
    let w = [load(1), vop2("v_and_b32", 2, c(4), 1), vopc("v_cmp_eq_u32", c(0), 2), end()];
    assert_eq!(bits0(&w), 4);
    // The constant in the other operand slot (VOP3 form: S0 the value).
    let w = [load(1), vop3("v_and_b32", 2, [v(1), c(4), 0]), vopc("v_cmp_eq_u32", c(0), 2), end()];
    assert_eq!(bits0(&w), 4);
}

/// An or with a constant gives the bits the constant sets no dependence on the fetch.
#[test]
fn an_or_with_a_constant_drops_the_bits_it_sets() {
    let w = [load(1), vop2("v_or_b32", 2, c(4), 1), exp(2), end()];
    assert_eq!(bits0(&w), !4u32);
}

#[test]
fn a_bit_field_extract_with_constants_keeps_the_field() {
    // v_bfe_u32 v2, v1, 2, 1 (D.u = (S0.u >> S1.u[4:0]) & ((1 << S2.u[4:0]) - 1)): bit 2.
    let w = [load(1), vop3("v_bfe_u32", 2, [v(1), c(2), c(1)]), exp(2), end()];
    assert_eq!(bits0(&w), 4);
    // Offset 4, width 3: bits 4 to 6.
    let w = [load(1), vop3("v_bfe_u32", 2, [v(1), c(4), c(3)]), exp(2), end()];
    assert_eq!(bits0(&w), 0x70);
}

/// A signed field extract depends on its field's bits only: width 1 is one bit (the real pixel stage of the 1-1 frame extracts bit 2 of the
/// stencil byte this way), width 3 at offset 2 is bits 2 to 4.
#[test]
fn a_signed_bit_field_extract_depends_on_its_field() {
    let w = [load(1), vop3("v_bfe_i32", 2, [v(1), c(2), c(1)]), exp(2), end()];
    assert_eq!(bits0(&w), 4);
    let w = [load(1), vop3("v_bfe_i32", 2, [v(1), c(2), c(3)]), exp(2), end()];
    assert_eq!(bits0(&w), 0x1c);
    // A field past the dword (offset 30, width 8) is bits 30 and 31.
    let w = [load(1), vop3("v_bfe_i32", 2, [v(1), c(30), c(8)]), exp(2), end()];
    assert_eq!(bits0(&w), 0xC000_0000);
    // A width of 0 is the constant 0.
    let w = [load(1), vop3("v_bfe_i32", 2, [v(1), c(2), c(0)]), exp(2), end()];
    assert_eq!(bits0(&w), 0);
}

#[test]
fn shifts_and_masks_chain() {
    // v_lshrrev_b32 v2, 2, v1; v_and_b32 v3, 1, v2: bit 2.
    let w = [load(1), vop2("v_lshrrev_b32", 2, c(2), 1), vop2("v_and_b32", 3, c(1), 2), exp(3), end()];
    assert_eq!(bits0(&w), 4);
    // v_lshlrev_b32 v2, 3, v1; v_and_b32 v3, 0x20, v2 (0x20 is bit 5: bit 2 of the fetch shifted up by 3).
    let lit = vec![op_of(Enc::Vop2, "v_and_b32") << 25 | 3 << 17 | 2 << 9 | 255, 0x20];
    let w = [load(1), vop2("v_lshlrev_b32", 2, c(3), 1), lit, exp(3), end()];
    assert_eq!(bits0(&w), 4);
    // A shift out: bit 31 shifted left by 1 leaves nothing positional (the export carries a constant 0).
    let w = [load(1), vop2("v_lshrrev_b32", 2, c(31), 1), vop2("v_lshlrev_b32", 3, c(31), 2), exp(3), end()];
    assert_eq!(bits0(&w), 1 << 31);
    let w = [load(1), vop2("v_lshlrev_b32", 2, c(31), 1), vop2("v_lshrrev_b32", 3, c(31), 2), vop2("v_and_b32", 4, c(2), 3), exp(4), end()];
    assert_eq!(bits0(&w), 0);
}

#[test]
fn a_raw_export_and_arithmetic_depend_on_every_bit() {
    assert_eq!(bits0(&[load(1), exp(1), end()]), !0);
    // add, then and: the and cannot narrow a sum.
    let w = [load(1), vop2("v_add_u32", 2, c(1), 1), vop2("v_and_b32", 3, c(4), 2), exp(3), end()];
    assert_eq!(bits0(&w), !0);
    // Nothing reaches a sink: nothing depends on the fetch.
    assert_eq!(bits0(&[load(1), vop2("v_and_b32", 2, c(4), 1), end()]), 0);
    // A fetched value overwritten by a constant before the export.
    assert_eq!(bits0(&[load(1), vop1("v_mov_b32", 1, c(7)), exp(1), end()]), 0);
}

#[test]
fn a_component_not_exported_is_not_used() {
    // dmask 6: components 1 and 2 land in v1 and v2; only v2 is exported.
    let f = fetched(&[image("image_load", 6, 0, 1), exp(2), end()]).unwrap();
    assert_eq!(f.bits, [0, 0, !0, 0]);
    assert!(!f.sampled && !f.gathered);
}

/// A write under a narrowed EXEC only takes the lanes it runs in: the lanes that skipped the region keep the fetch.
#[test]
fn an_if_region_narrows_only_its_lanes() {
    let cmp = vopc("v_cmp_eq_u32", c(0), 0);
    let save = sop1("s_and_saveexec_b64", 2, VCC);
    let narrow = vop2("v_and_b32", 1, c(4), 1);
    let restore = sop1("s_mov_b64", EXEC, 2);
    // The lanes outside the region export the fetch whole.
    assert_eq!(bits0(&[load(1), cmp.clone(), save.clone(), narrow.clone(), restore.clone(), exp(1), end()]), !0);
    // The else region (s_andn2_b64 exec, s[2:3], exec: the lanes the first region left out) narrows the rest.
    let els = sop2("s_andn2_b64", EXEC, 2, EXEC);
    assert_eq!(bits0(&[load(1), cmp, save, narrow.clone(), els, narrow, restore, exp(1), end()]), 4);
}

#[test]
fn a_loop_ends_and_keeps_what_its_body_keeps() {
    // s_mov_b32 s4, 0; L: v_and_b32 v1, 4, v1; s_add_u32 s4, s4, 1; s_cmp_lt_u32 s4, 3; s_cbranch_scc1 L; export.
    let body = cat(&[vop2("v_and_b32", 1, c(4), 1), sop2("s_add_u32", 4, 4, c(1)), sopc("s_cmp_lt_u32", 4, c(3))]);
    let back = -(body.len() as i32) - 1;
    let w = [load(1), sop1("s_mov_b32", 4, c(0)), body, sopp("s_cbranch_scc1", back), exp(1), end()];
    assert_eq!(bits0(&w), 4);
    // A body that adds keeps every bit.
    let body = cat(&[vop2("v_add_u32", 1, c(1), 1), sop2("s_add_u32", 4, 4, c(1)), sopc("s_cmp_lt_u32", 4, c(3))]);
    let back = -(body.len() as i32) - 1;
    let w = [load(1), sop1("s_mov_b32", 4, c(0)), body, sopp("s_cbranch_scc1", back), exp(1), end()];
    assert_eq!(bits0(&w), !0);
}

#[test]
fn a_lane_read_is_a_sink() {
    // v_and_b32 v2, 4, v1; v_readfirstlane_b32 s5, v2: bit 2.
    let w = [load(1), vop2("v_and_b32", 2, c(4), 1), vop1("v_readfirstlane_b32", 5, v(2)), end()];
    assert_eq!(bits0(&w), 4);
    let w = [load(1), vop1("v_readfirstlane_b32", 5, v(1)), end()];
    assert_eq!(bits0(&w), !0);
}

#[test]
fn an_address_is_a_sink() {
    // The fetched value is the coordinate of the next fetch.
    let w = [load(1), image("image_load", 1, 1, 3), end()];
    assert_eq!(bits0(&w), !0);
}

#[test]
fn a_jump_the_analysis_does_not_follow_is_named() {
    let w = [load(1), exp(1), sop1("s_setpc_b64", 0, 0), end()];
    assert_eq!(fetched(&w), Err(FETCH_FLOW_UNFOLLOWED));
}

#[test]
fn forms_are_told_apart() {
    // A compare sample gives every bit of every component to its returned register.
    let w = [image("image_sample_c", 1, 0, 1), exp(1), end()];
    let f = fetched(&w).unwrap();
    assert_eq!(f.bits[0], !0);
    // A plain sample is exact but filter-dependent.
    let f = fetched(&[image("image_sample", 1, 0, 1), vop2("v_and_b32", 2, c(4), 1), exp(2), end()]).unwrap();
    assert!(f.sampled);
    assert_eq!(f.bits[0], 4);
    // A get_resinfo returns the shape, not the contents.
    assert_eq!(bits0(&[image("image_get_resinfo", 1, 0, 1), exp(1), end()]), 0);
}

// ---- thread ids ----

/// `s_load_dwordx4 s[48:51], s[0:1], 0x8` (the global base's pointer), the address `v_lshlrev_b32 v1, 4, v0` and
/// `global_load_dwordx2 v[2:3], v1, s48 offset:16`.
fn global_x2(addr_reg_shift: Vec<u32>) -> Vec<u32> {
    let mut w = vec![0xf4080c00, 0xfa000008];
    w.extend(addr_reg_shift);
    w.extend([0xDC00_0000 | op_of(Enc::Global, "global_load_dwordx2") << 18 | 2 << 14 | 16, 0x02300001, END]);
    w
}

fn extent(words: &[u32], seeds: &Seeds) -> Option<u32> {
    let code = decode_program(words).unwrap();
    let plan = analyze_seeded(&code, 2, 0, false, seeds);
    let g: Vec<_> = plan.resources.iter().filter(|r| r.kind == ResKind::Global).collect();
    assert_eq!(g.len(), 1);
    g[0].proven_extent
}

/// RDNA2 ISA 3.12.2: VGPR0 holds the thread id in the group, X dimension. A group of 64 threads in X gives `v0 <= 63`, so a load of 8
/// bytes at `v0 * 16 + 16` reaches `16 + 16 * 63 + 8` bytes.
#[test]
fn a_thread_id_bounds_a_global_access() {
    let words = global_x2(vop2("v_lshlrev_b32", 1, c(4), 0));
    let seeds = Seeds { tid_max: [Some(63), None, None], hull_user: None, rings: [None; 2], front_vgpr: None };
    assert_eq!(extent(&words, &seeds), Some(0x408));
    // A bigger group reaches further.
    assert_eq!(extent(&words, &Seeds { tid_max: [Some(255), None, None], hull_user: None, rings: [None; 2], front_vgpr: None }), Some(16 + 16 * 255 + 8));
    // Unseeded: nothing is proven.
    assert_eq!(extent(&words, &Seeds::default()), None);
    // The Y id is not seeded when the axis is not initialised: an offset from v1 stays unproven.
    let words = global_x2(vop2("v_lshlrev_b32", 1, c(4), 1));
    assert_eq!(extent(&words, &seeds), None);
    assert_eq!(extent(&words, &Seeds { tid_max: [Some(63), Some(3), None], hull_user: None, rings: [None; 2], front_vgpr: None }), Some(16 + 16 * 3 + 8));
    // An offset that adds an unbounded register is not proven.
    let words = global_x2(cat(&[vop2("v_lshlrev_b32", 1, c(4), 0), vop2("v_add_u32", 1, v(5), 1)]));
    assert_eq!(extent(&words, &seeds), None);
}

/// A launch changes nothing for a program that does not read the thread ids, and `analyze_seeded` with no seeds is `analyze_opts`.
#[test]
fn seeds_change_nothing_without_a_use() {
    let words = global_x2(vop2("v_lshlrev_b32", 1, c(4), 0));
    let code = decode_program(&words).unwrap();
    let a = analyze_opts(&code, 2, 0, false);
    let b = analyze_seeded(&code, 2, 0, false, &Seeds::default());
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
    assert_eq!(format!("{:?}", analyze(&code, 2, 0)), format!("{a:?}"));
}

/// A program that sets EXEC itself (the title's #1082 starts with `s_bfm_b64 exec_lo, 10, 0`, RDNA2 ISA SOP2: "D.u64 = ((1ULL <<
/// S0.u32[5:0]) - 1) << S1.u32[5:0]") keeps the thread-id facts: every lane that runs is a thread of the group, so `v0 <= 63`
/// bounds the load whatever EXEC the program writes (an EXEC that is not followed included).
#[test]
fn a_program_that_writes_exec_keeps_the_thread_id_bound() {
    let load = global_x2(vop2("v_lshlrev_b32", 1, c(4), 0));
    let seeds = Seeds { tid_max: [Some(63), None, None], hull_user: None, rings: [None; 2], front_vgpr: None };
    let mut words = sop2("s_bfm_b64", 126, c(10), c(0));
    words.extend(load.clone());
    assert_eq!(extent(&words, &seeds), Some(0x408));
    // An EXEC built from a scalar register that is not known is the same.
    let mut words = sop1("s_mov_b64", 126, 4);
    words.extend(load.clone());
    assert_eq!(extent(&words, &seeds), Some(0x408));
    // Where it must change nothing: no launch, no bound; an unbounded offset stays unproven under the same EXEC writes.
    let mut words = sop2("s_bfm_b64", 126, c(10), c(0));
    words.extend(load);
    assert_eq!(extent(&words, &Seeds::default()), None);
    let mut words = sop2("s_bfm_b64", 126, c(10), c(0));
    words.extend(global_x2(cat(&[vop2("v_lshlrev_b32", 1, c(4), 0), vop2("v_add_u32", 1, v(5), 1)])));
    assert_eq!(extent(&words, &seeds), None);
}
