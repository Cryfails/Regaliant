//! The cross-lane forms the native compute store has proven, and the check that refuses the rest.
//!
//! Called by `compute::lower` before the program is lowered: a shape with a cross-lane form not proven where it stands is
//! refused `cross_lane_unproven:<key>`. (The old core's per-lane list no longer decides this: it is a speed mode of the old
//! core, not a statement about what the translator computes.) A replay with the call first built 65 of the 103 title shapes
//! before the `s_mov_b64 exec, X` rule below was added.
//!
//! A wave64 guest program reads other lanes through DPP, permlanes, lane reads and the LDS lane-exchange
//! instructions. The translator emulates each invocation as one lane and exchanges values with Vulkan subgroup
//! operations, so a form is exact only where its result was measured equal to the ISA guide's own definition.
//! `gpu/lane_probe.rs` (test only, ignored) builds each form from the game's exact words, runs it through
//! `compute::lower`'s own translation on the AMD integrated GPU (1002:164E, subgroup sizes 32 and 64 and the default),
//! and compares every lane with a CPU model written from the RDNA2 ISA guide, over 77 EXEC patterns.
//!
//! Measured (guide sections in brackets), all lanes equal:
//! - DPP16 `row_shr:1/2/4/8` (0x111, 0x112, 0x114, 0x118), bound_ctrl 0, fetch_inactive 0, bank and row masks f, for
//!   v_or_b32, v_min_f32 and v_max_f32, also with the destination, source and second operand one register: equal
//!   under a full EXEC only. Under a partial EXEC the translator skips the write where the source lane is off
//!   and the guide's rule reads zero, so they differ there (section 6.9: scans need a full EXEC).
//! - DPP16 `quad_perm [1,0,3,2]` (0xb1) and `row_ror:8` (0x128; `row_half_mirror` is 0x141, not measured), bound_ctrl 1, for
//!   v_mov_b32 and v_sub_f32: equal under every one of the 77 EXEC patterns.
//! - v_permlanex16_b32 with both lane selects -1, opsel 2 (bound_ctrl 1, fetch_inactive 0; section 12.12): equal where the guide
//!   defines the result (a full EXEC; with lanes off it does not, so it counts as proven under a full EXEC only). Section 6.10:
//!   it may not follow a v_cmpx directly, which the scan refuses.
//! - v_readlane_b32 with a constant lane (0, 17, 31, 40, 63): equal under every pattern (section 12.12, V_READLANE_B32:
//!   it ignores EXEC).
//! - v_readfirstlane_b32 (section 12.8: the first set EXEC lane, lane 0 if EXEC is 0): equal under a full EXEC. With lane 0 off and the first set lane in the upper half the
//!   translator reads another lane (differs on lane63 and high32 at subgroup 64 and the default size).
//! - ds_write_addtid_b32 / ds_read_addtid_b32 (section 12.13) with offset0 0, 4 or 64 and offset1 0, M0 0, 128 or 256: equal under every pattern.
//!   The probe ran (M0, offset0) as (0, 0), (128, 0), (0, 64) and (256, 4) only, so M0 is measured in {0, 128, 256} only. The scan
//!   does not follow M0: the key says what was measured (`:m0 0|128|256 only`), the check does not verify it.
//!
//! Register aliasing: the DPP and permlanex16 keys carry the equalities among their registers (`alias`). Only the combinations
//!   the probe ran are listed: the reduction forms with all registers distinct and with the destination, DPP source and second
//!   operand one register (v_or_b32 by the game's composite reduction, v_min_f32 and v_max_f32 by their own cases); v_mov_b32 and
//!   v_sub_f32 with distinct registers, v_sub_f32 also with the DPP source and second operand one register; permlanex16 with the
//!   destination and source distinct. Any other aliasing was never measured, so its key is not listed and it is refused.
//!
//! The scan keeps two facts: whether EXEC is known all ones, and which SGPR pair EXEC is known equal to. Full holds at the
//! program start of a wave64 program whose group is a multiple of 64 threads (guide section 3.12.1, Table 6: EXEC starts as the
//! work-item valid mask, and section 1: waves are 64 work-items, so every lane has a work-item), after `s_mov_b64 exec, -1`,
//! and after `s_orn2_saveexec_b64 *, exec` (section 12.3, S_ORN2_SAVEEXEC_B64: "D.u64 = EXEC; EXEC = S0.u64 | ~EXEC"
//! gives all ones whatever EXEC was). The pair fact is set by `s_mov_b64 exec, X` (X an even SGPR pair, VCC or a TTMP pair)
//! and says EXEC equals X (operand codes: guide Table 10, SGPR 0 to 105, VCC 106 and 107, TTMP 108 to 123); then `s_orn2_saveexec_b64 *, X` computes X | ~X, all ones, so it too leaves EXEC full. The pair fact
//! is dropped at a branch target, at any other EXEC write, and at any instruction that may write X or X+1: a scalar ALU or
//! scalar memory destination covering them, a vector ALU instruction with a scalar destination (lane reads, compares,
//! the carry and scale forms; any SDWA compare), the implicit VCC writers when X is VCC (VOPC, the carry forms of VOP2),
//! and `s_movrel*`. Any other write to EXEC and any branch target clears the full fact. Anything else is unknown.

use rdna::{Enc, Ext, Inst};
use std::collections::HashSet;

/// Where a proven form holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Exec {
    /// Under every EXEC measured.
    Any,
    /// Under a full EXEC only.
    Full,
}

/// Proven forms: the key `form` builds, and where it holds. A key lists the register equalities and M0 range measured.
pub(crate) const PROVEN: &[(&str, Exec)] = &[
    ("dpp16:v_or_b32:0x111:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_or_b32:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_or_b32:0x112:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_or_b32:0x112:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_or_b32:0x114:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_or_b32:0x114:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_or_b32:0x118:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_or_b32:0x118:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_min_f32:0x111:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_min_f32:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_min_f32:0x112:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_min_f32:0x112:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_min_f32:0x114:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_min_f32:0x114:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_min_f32:0x118:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_min_f32:0x118:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_max_f32:0x111:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_max_f32:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_max_f32:0x112:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_max_f32:0x112:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_max_f32:0x114:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_max_f32:0x114:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_max_f32:0x118:bc0:fi0:bank f:row f:alias none", Exec::Full),
    ("dpp16:v_max_f32:0x118:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_mov_b32:0xb1:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0xb1:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0xb1:bc1:fi0:bank f:row f:alias s0=s1", Exec::Any),
    ("dpp16:v_mov_b32:0x128:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0x128:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0x128:bc1:fi0:bank f:row f:alias s0=s1", Exec::Any),
    ("permlanex16:s1=193:s2=193:opsel2:alias none", Exec::Full),
    ("readlane:imm0", Exec::Any),
    ("readlane:imm17", Exec::Any),
    ("readlane:imm31", Exec::Any),
    ("readlane:imm40", Exec::Any),
    ("readlane:imm63", Exec::Any),
    ("readfirstlane", Exec::Full),
    ("addtid:ds_write_addtid_b32:off0=0:off1=0:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_write_addtid_b32:off0=4:off1=0:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_write_addtid_b32:off0=64:off1=0:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=0:off1=0:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=4:off1=0:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=64:off1=0:m0 0|128|256 only", Exec::Any),
];

/// The VOP3 modifier bits (abs, clamp, neg, omod) as one number, 0 when none is set.
fn vop3_mods(i: &Inst) -> u32 {
    (i.w0 >> 8 & 7) | (i.w0 >> 15 & 1) << 3 | (i.w1 >> 29 & 7) << 4 | (i.w1 >> 27 & 3) << 7
}

/// The equalities among register indices `regs` (name, index), as `none` or the equal pairs in order: `d=s0,s0=s1`.
fn alias(regs: &[(&str, u32)]) -> String {
    let mut pairs = Vec::new();
    for (n, (a, x)) in regs.iter().enumerate() {
        for (b, y) in &regs[n + 1..] {
            if x == y {
                pairs.push(format!("{a}={b}"));
            }
        }
    }
    if pairs.is_empty() { "none".into() } else { pairs.join(",") }
}

/// The aliasing part of a DPP16 key: the destination, DPP source and (VOP2) second operand registers. Other encodings
/// are `unmodeled`, which no listed key has.
fn dpp_alias(i: &Inst, d: u32) -> String {
    let dsrc = d & 0xFF;
    match i.enc {
        Enc::Vop1 => alias(&[("d", i.vdst() as u32), ("s0", dsrc)]),
        Enc::Vop2 => alias(&[("d", i.vdst() as u32), ("s0", dsrc), ("s1", i.w0 >> 9 & 0xFF)]),
        _ => "unmodeled".into(),
    }
}

/// The key of `i` if it is a cross-lane form (or an addtid form), else None.
pub(crate) fn form(i: &Inst) -> Option<String> {
    let name = i.base_name()?;
    match i.ext {
        Ext::Dpp16(d) => {
            let ctrl = d >> 8 & 0x1FF;
            let (fi, bc, mods, bank, row) = (d >> 18 & 1, d >> 19 & 1, d >> 20 & 0xF, d >> 24 & 0xF, d >> 28);
            let tail = if mods == 0 { String::new() } else { format!(":mods{mods:x}") };
            return Some(format!("dpp16:{name}:{ctrl:#x}:bc{bc}:fi{fi}:bank {bank:x}:row {row:x}{tail}:alias {}", dpp_alias(i, d)));
        }
        Ext::Dpp8(..) => return Some(format!("dpp8:{name}")),
        _ => {}
    }
    match name {
        "v_readlane_b32" => {
            let lane = i.src(1);
            let tail = if vop3_mods(i) == 0 { String::new() } else { format!(":mods{:x}", vop3_mods(i)) };
            Some(if (128..192).contains(&lane) { format!("readlane:imm{}{tail}", lane - 128) } else { format!("readlane:src{lane}{tail}") })
        }
        "v_readfirstlane_b32" => Some("readfirstlane".into()),
        "v_permlanex16_b32" => {
            let tail = if vop3_mods(i) == 0 { String::new() } else { format!(":mods{:x}", vop3_mods(i)) };
            // The destination against the source register (a VGPR is 256 + its index); the lane selects are in the key.
            let al = alias(&[("d", i.vdst() as u32 + 256), ("s0", i.src(0) as u32)]);
            Some(format!("permlanex16:s1={}:s2={}:opsel{:x}{tail}:alias {al}", i.src(1), i.src(2), i.w0 >> 11 & 0xF))
        }
        "v_permlane16_b32" | "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" => Some(name.to_string()),
        "ds_write_addtid_b32" | "ds_read_addtid_b32" => Some(format!("addtid:{name}:off0={}:off1={}:m0 0|128|256 only", i.ds_offset0(), i.ds_offset1())),
        _ => None,
    }
}

/// Whether `i` writes EXEC (an explicit destination, a save-exec or wrexec form (`s_andn1_wrexec_b32/b64`,
/// `s_andn2_wrexec_b32/b64`), or a v_cmpx).
fn writes_exec(i: &Inst) -> bool {
    let name = i.base_name().unwrap_or("");
    // s_movreld writes SGPR[D.addr + M0] (ISA section 12.3, S_MOVRELD_B32/B64): M0 is not known here, so it may be EXEC.
    if name.contains("saveexec") || name.contains("wrexec") || name.starts_with("v_cmpx") || name.starts_with("s_movreld") {
        return true;
    }
    let is_exec = |r: u16| matches!(r, 126 | 127);
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Smem => is_exec(i.sdst()),
        // An SDWA compare with SD set writes its SDST (ISA section 13.3.8, SDWAB fields SDST and SD).
        Enc::Vopc => i.sdwa_sdst().is_some_and(is_exec),
        Enc::Vop3 | Enc::Vop3p => is_exec(i.sdst()) || is_exec(i.vdst()),
        Enc::Vop1 => name == "v_readfirstlane_b32" && is_exec(i.vdst()),
        _ => false,
    }
}

/// Whether `i` leaves EXEC all ones whatever it was: `s_mov_b64 exec, -1` and `s_orn2_saveexec_b64 *, exec`; and
/// `s_orn2_saveexec_b64 *, X` where EXEC is known equal to the pair X (`exec_eq`): EXEC = X | ~X.
fn sets_exec_full(i: &Inst, exec_eq: Option<u16>) -> bool {
    match (i.enc, i.base_name()) {
        (Enc::Sop1, Some("s_mov_b64")) => i.sdst() == 126 && i.ssrc0() == 193,
        (Enc::Sop1, Some("s_orn2_saveexec_b64")) => i.ssrc0() == 126 || exec_eq == Some(i.ssrc0()),
        _ => false,
    }
}

/// The SGPR pair X when `i` is `s_mov_b64 exec, X` with X an even SGPR pair (s0..s105), VCC or a TTMP pair, else None.
fn copies_exec_from(i: &Inst) -> Option<u16> {
    if (i.enc, i.base_name()) != (Enc::Sop1, Some("s_mov_b64")) || i.sdst() != 126 {
        return None;
    }
    let x = i.ssrc0();
    ((x <= 104 || x == 106 || (108..=122).contains(&x)) && x % 2 == 0).then_some(x)
}

/// Whether `i` may write SGPR `x` or `x + 1`. Conservative: where the destination cannot be told apart, it says yes.
fn may_write_sgpr_pair(i: &Inst, x: u16) -> bool {
    // A destination register `d` of 1 or 2 dwords covers x or x + 1.
    let hits = |d: u16| d + 1 >= x && d <= x + 1;
    let name = i.base_name().unwrap_or("");
    let vcc = x == 106;
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => i.base_name().is_none() || hits(i.sdst()) || name.starts_with("s_movrel"),
        // A load of up to 16 dwords at sdst.
        Enc::Smem => i.sdst() <= x + 1 && i.sdst() + 15 >= x,
        Enc::Vop1 => name == "v_readfirstlane_b32" && hits(i.vdst()),
        Enc::Vop2 => i.base_name().is_none() || (vcc && (name.contains("_co_") || name.contains("addc") || name.contains("subb"))),
        Enc::Vopc => vcc || matches!(i.ext, Ext::Sdwa(_)),
        Enc::Vop3 | Enc::Vop3p => {
            i.base_name().is_none()
                || ((name.starts_with("v_cmp") || name.starts_with("v_readlane") || name.starts_with("v_readfirstlane")) && hits(i.vdst()))
                || (i.is_vop3b() && hits((i.w0 >> 8 & 0x7F) as u16))
        }
        _ => false,
    }
}

/// The first cross-lane form of `insts` that is not proven where it stands, as its key (with `@exec_not_full` where
/// it holds under a full EXEC only and the scan cannot show one, `@wave32` for a wave32 program: the probe ran wave64).
pub(crate) fn unproven_cross_lane(insts: &[Inst], wave64: bool, group_threads: u64) -> Option<String> {
    let targets: HashSet<u32> = insts.iter().filter_map(|i| i.branch_target()).collect();
    let mut full = wave64 && group_threads % 64 == 0;
    let mut exec_eq: Option<u16> = None;
    let mut prev_cmpx = false;
    for i in insts {
        if targets.contains(&i.pc) {
            full = false;
            exec_eq = None;
        }
        if let Some(key) = form(i) {
            if prev_cmpx && key.starts_with("permlane") {
                return Some(format!("{key}@after_cmpx"));
            }
            if !wave64 {
                return Some(format!("{key}@wave32"));
            }
            match PROVEN.iter().find(|(k, _)| *k == key) {
                None => return Some(key),
                Some((_, Exec::Full)) if !full => return Some(format!("{key}@exec_not_full")),
                Some(_) => {}
            }
        }
        prev_cmpx = i.base_name().is_some_and(|n| n.starts_with("v_cmpx"));
        if sets_exec_full(i, exec_eq) {
            full = true;
            exec_eq = None;
        } else if writes_exec(i) {
            full = false;
            exec_eq = copies_exec_from(i);
        } else if exec_eq.is_some_and(|x| may_write_sgpr_pair(i, x)) {
            exec_eq = None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::lane_probe::asm::{self, *};

    fn decode(words: &[u32]) -> Vec<Inst> {
        rdna::decode_program(words).unwrap()
    }

    /// The game's OR-reduction block (DPP row_shr 1, 2, 4, 8; permlanex16; readlane 31 and 63).
    fn reduce() -> Vec<u32> {
        let mut p = Vec::new();
        for ctrl in [0x111, 0x112, 0x114, 0x118] {
            p.extend(asm::vop2_dpp("v_or_b32", 1, 1, 1, ctrl, 0, 0, 0xF, 0xF));
        }
        p.extend(asm::vop3("v_permlanex16_b32", 0, v(1), NEG1, NEG1, 2));
        p.extend(asm::vop3("v_readlane_b32_e64", 28, v(1), k(31), 0, 0));
        p.extend(asm::vop3("v_readlane_b32_e64", 29, v(1), k(63), 0, 0));
        p
    }

    fn with(head: Vec<u32>, body: Vec<u32>) -> Vec<u32> {
        head.into_iter().chain(body).chain(asm::sopp("s_endpgm", 0)).collect()
    }

    #[test]
    fn the_games_reduction_is_proven_after_orn2_saveexec_and_not_after_a_partial_exec() {
        // s_orn2_saveexec_b64 is SOP1: vcc = exec; exec = exec | ~exec.
        let orn2 = asm::sop1("s_orn2_saveexec_b64", VCC, EXEC);
        let full = with(orn2, reduce());
        assert_eq!(unproven_cross_lane(&decode(&full), true, 64), None);
        // The same block after `s_mov_b64 exec, vcc` (EXEC unknown): the first row_shr form is held back.
        let unknown = with(asm::sop1("s_mov_b64", EXEC, VCC), reduce());
        assert_eq!(unproven_cross_lane(&decode(&unknown), true, 64).as_deref(), Some("dpp16:v_or_b32:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1@exec_not_full"));
        // `s_mov_b64 exec, -1` is a full EXEC again.
        let again = with([asm::sop1("s_mov_b64", EXEC, VCC), asm::sop1("s_mov_b64", EXEC, NEG1)].concat(), reduce());
        assert_eq!(unproven_cross_lane(&decode(&again), true, 64), None);
        // A v_cmpx in between clears it.
        let cmpx = with([asm::sop1("s_mov_b64", EXEC, NEG1), asm::vopc("v_cmpx_lg_u32", ZERO, v(6))].concat(), reduce());
        assert!(unproven_cross_lane(&decode(&cmpx), true, 64).unwrap().ends_with("@exec_not_full"));
    }

    #[test]
    fn a_branch_target_clears_the_full_exec() {
        // s_mov_b64 exec, -1; s_cbranch_execz +0 (the next instruction is its own target); the reduction.
        let p = with([asm::sop1("s_mov_b64", EXEC, NEG1), asm::sopp("s_cbranch_execz", 0)].concat(), reduce());
        assert!(unproven_cross_lane(&decode(&p), true, 64).unwrap().ends_with("@exec_not_full"));
    }

    #[test]
    fn the_gradient_forms_hold_under_any_exec_and_other_controls_are_refused() {
        let grad = |ctrl: u32, name: &str, bc: u32| {
            let body = if name == "v_mov_b32" { asm::vop1_dpp(name, 3, 1, ctrl, bc, 0, 0xF, 0xF) } else { asm::vop2_dpp(name, 3, 1, 5, ctrl, bc, 0, 0xF, 0xF) };
            with(asm::sop1("s_mov_b64", EXEC, VCC), body)
        };
        for ctrl in [0xb1, 0x128] {
            for name in ["v_mov_b32", "v_sub_f32"] {
                assert_eq!(unproven_cross_lane(&decode(&grad(ctrl, name, 1)), true, 8), None, "{name} {ctrl:#x}");
            }
        }
        // bound_ctrl 0 on a gradient control, another control (row_ror 3), a fetch-inactive set.
        assert_eq!(unproven_cross_lane(&decode(&grad(0xb1, "v_sub_f32", 0)), true, 64).as_deref(), Some("dpp16:v_sub_f32:0xb1:bc0:fi0:bank f:row f:alias none"));
        assert_eq!(unproven_cross_lane(&decode(&grad(0x123, "v_mov_b32", 1)), true, 64).as_deref(), Some("dpp16:v_mov_b32:0x123:bc1:fi0:bank f:row f:alias none"));
        let fi = with(vec![], asm::vop2_dpp("v_sub_f32", 3, 1, 5, 0xb1, 1, 1, 0xF, 0xF));
        assert_eq!(unproven_cross_lane(&decode(&fi), true, 64).as_deref(), Some("dpp16:v_sub_f32:0xb1:bc1:fi1:bank f:row f:alias none"));
    }

    #[test]
    fn a_wrexec_write_clears_the_full_exec() {
        for name in ["s_andn1_wrexec_b64", "s_andn2_wrexec_b64"] {
            let p = with([asm::sop1("s_mov_b64", EXEC, NEG1), asm::sop1(name, VCC, VCC)].concat(), reduce());
            assert!(unproven_cross_lane(&decode(&p), true, 64).unwrap().ends_with("@exec_not_full"), "{name}");
        }
    }

    #[test]
    fn a_register_aliasing_the_probe_did_not_run_is_refused_by_its_key() {
        let one = |d: u32, s0: u32, s1: u32| with(vec![], asm::vop2_dpp("v_or_b32", d, s0, s1, 0x111, 0, 0, 0xF, 0xF));
        // Distinct registers and all one register were run (the start of a 64 thread group is a full EXEC).
        assert_eq!(unproven_cross_lane(&decode(&one(3, 1, 5)), true, 64), None);
        assert_eq!(unproven_cross_lane(&decode(&one(1, 1, 1)), true, 64), None);
        // A shared source and second operand with another destination was run for v_sub_f32 only, not v_or_b32.
        assert_eq!(unproven_cross_lane(&decode(&one(3, 1, 1)), true, 64).as_deref(), Some("dpp16:v_or_b32:0x111:bc0:fi0:bank f:row f:alias s0=s1"));
        assert_eq!(unproven_cross_lane(&decode(&one(1, 1, 5)), true, 64).as_deref(), Some("dpp16:v_or_b32:0x111:bc0:fi0:bank f:row f:alias d=s0"));
    }

    #[test]
    fn readfirstlane_needs_a_full_exec_and_the_start_of_a_64_thread_group_is_one() {
        let p = with(vec![], asm::vop1("v_readfirstlane_b32", 7, v(3)));
        assert_eq!(unproven_cross_lane(&decode(&p), true, 64), None);
        assert_eq!(unproven_cross_lane(&decode(&p), true, 128), None);
        assert_eq!(unproven_cross_lane(&decode(&p), true, 40).as_deref(), Some("readfirstlane@exec_not_full"));
        assert_eq!(unproven_cross_lane(&decode(&p), false, 64).as_deref(), Some("readfirstlane@wave32"));
        let after = with(asm::sop1("s_mov_b64", EXEC, VCC), asm::vop1("v_readfirstlane_b32", 7, v(3)));
        assert_eq!(unproven_cross_lane(&decode(&after), true, 64).as_deref(), Some("readfirstlane@exec_not_full"));
    }

    #[test]
    fn lane_reads_by_other_lanes_and_the_lds_exchanges_are_refused() {
        let lane = |n: u32| with(vec![], asm::vop3("v_readlane_b32_e64", 28, v(1), k(n), 0, 0));
        assert_eq!(unproven_cross_lane(&decode(&lane(31)), true, 8), None);
        assert_eq!(unproven_cross_lane(&decode(&lane(5)), true, 8).as_deref(), Some("readlane:imm5"));
        let sgpr = with(vec![], asm::vop3("v_readlane_b32_e64", 28, v(1), 4, 0, 0));
        assert_eq!(unproven_cross_lane(&decode(&sgpr), true, 8).as_deref(), Some("readlane:src4"));
        let swz = with(vec![], asm::ds("ds_swizzle_b32", 0, 0, 1, 0, 0));
        assert_eq!(unproven_cross_lane(&decode(&swz), true, 64).as_deref(), Some("ds_swizzle_b32"));
        let addtid = |off: u32| with(vec![], asm::ds("ds_read_addtid_b32", 0, 0, 1, off, 0));
        assert_eq!(unproven_cross_lane(&decode(&addtid(0)), true, 8), None);
        assert_eq!(unproven_cross_lane(&decode(&addtid(8)), true, 8).as_deref(), Some("addtid:ds_read_addtid_b32:off0=8:off1=0:m0 0|128|256 only"));
        // No cross-lane form: nothing to refuse.
        let plain = with(vec![], asm::vop2("v_or_b32", 1, v(1), 1));
        assert_eq!(unproven_cross_lane(&decode(&plain), true, 8), None);
    }

    /// The game's second reduction of cs 0x1008a08e00 (pc 0xe7c to 0xeb8): `s_mov_b64 exec, s42`, zeroing moves, `s_orn2_saveexec_b64
    /// vcc, s42`, the reduction. Between the moves and the orn2 the program may do `extra`.
    fn s42_block(extra: Vec<u32>) -> Vec<u32> {
        let head = [asm::sop1("s_mov_b64", EXEC, 42), asm::vop1("v_mov_b32", 28, ZERO), asm::vop1("v_mov_b32", 20, ZERO), extra, asm::sop1("s_orn2_saveexec_b64", VCC, 42)].concat();
        with(head, reduce())
    }

    const EXEC_NOT_FULL: &str = "dpp16:v_or_b32:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1@exec_not_full";

    #[test]
    fn orn2_saveexec_of_the_pair_exec_was_copied_from_is_a_full_exec() {
        // Group of 8 threads: nothing is full at the start, so only the rule can make the reduction proven.
        assert_eq!(unproven_cross_lane(&decode(&s42_block(vec![])), true, 8), None);
        // The ISA gives X | ~X for EXEC == X; with the orn2 reading another pair it does not hold.
        let other = with([asm::sop1("s_mov_b64", EXEC, 42), asm::sop1("s_orn2_saveexec_b64", VCC, 44)].concat(), reduce());
        assert_eq!(unproven_cross_lane(&decode(&other), true, 8).as_deref(), Some(EXEC_NOT_FULL));
        // A write to s42 or s43 after the copy drops the fact (SALU, lane read, compare, scalar load); s44 does not.
        for extra in [asm::sop1("s_mov_b32", 42, ZERO), asm::sop1("s_mov_b32", 43, ZERO), asm::sop1("s_mov_b64", 42, ZERO), asm::sop1("s_mov_b64", 41, ZERO),
            asm::vop3("v_readlane_b32_e64", 43, v(1), k(31), 0, 0), asm::vop3("v_cmp_lt_f32", 42, v(1), v(2), 0, 0)] {
            assert_eq!(unproven_cross_lane(&decode(&s42_block(extra.clone())), true, 8).as_deref(), Some(EXEC_NOT_FULL), "{extra:x?}");
        }
        for extra in [asm::sop1("s_mov_b32", 44, ZERO), asm::vop3("v_readlane_b32_e64", 40, v(1), k(31), 0, 0)] {
            assert_eq!(unproven_cross_lane(&decode(&s42_block(extra.clone())), true, 8), None, "{extra:x?}");
        }
        // A second EXEC write between (another copy) and a branch target between drop it too.
        let again = with([asm::sop1("s_mov_b64", EXEC, 42), asm::sop1("s_mov_b64", EXEC, 10), asm::sop1("s_orn2_saveexec_b64", VCC, 42)].concat(), reduce());
        assert_eq!(unproven_cross_lane(&decode(&again), true, 8).as_deref(), Some(EXEC_NOT_FULL));
        let branch = with([asm::sop1("s_mov_b64", EXEC, 42), asm::sopp("s_cbranch_execz", 0), asm::sop1("s_orn2_saveexec_b64", VCC, 42)].concat(), reduce());
        assert_eq!(unproven_cross_lane(&decode(&branch), true, 8).as_deref(), Some(EXEC_NOT_FULL));
    }

    #[test]
    fn the_vcc_form_of_the_image_table_program_counts_as_full_and_a_vcc_write_between_does_not() {
        // s_mov_b64 exec, vcc; v_readlane s2, s3; s_orn2_saveexec_b64 vcc, vcc; the reduction.
        let block = |extra: Vec<u32>| {
            let head = [asm::sop1("s_mov_b64", EXEC, VCC), asm::vop3("v_readlane_b32_e64", 2, v(1), k(31), 0, 0), asm::vop3("v_readlane_b32_e64", 3, v(1), k(63), 0, 0), extra,
                asm::sop1("s_orn2_saveexec_b64", VCC, VCC)].concat();
            with(head, reduce())
        };
        assert_eq!(unproven_cross_lane(&decode(&block(vec![])), true, 8), None);
        // A VOPC (writes VCC) or a VOP3 compare into VCC between: unknown again.
        for extra in [asm::vopc("v_cmp_lt_f32", ZERO, v(6)), asm::vop3("v_cmp_lt_f32", 106, v(1), v(2), 0, 0)] {
            assert_eq!(unproven_cross_lane(&decode(&block(extra.clone())), true, 8).as_deref(), Some(EXEC_NOT_FULL), "{extra:x?}");
        }
    }
}
