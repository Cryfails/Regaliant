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

use rdna::translate::FirstLane;
use rdna::{Enc, Ext, Inst, OP_M0, OP_VGPR0};
use std::collections::{BTreeSet, HashSet};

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
    ("dpp16:v_add_f32:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_add_u32:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Full),
    ("dpp16:v_add_f32:0xb1:bc1:fi0:bank f:row f:alias d=s0,d=s1,s0=s1", Exec::Any),
    ("dpp16:v_mov_b32:0xb1:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0xb1:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0xb1:bc1:fi0:bank f:row f:alias s0=s1", Exec::Any),
    ("dpp16:v_mov_b32:0x128:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0x128:bc1:fi0:bank f:row f:alias none", Exec::Any),
    ("dpp16:v_sub_f32:0x128:bc1:fi0:bank f:row f:alias s0=s1", Exec::Any),
    ("permlanex16:s1=193:s2=193:opsel2:alias none", Exec::Full),
    ("readlane:imm0", Exec::Any),
    ("readlane:imm1", Exec::Any),
    ("readlane:imm6", Exec::Any),
    ("readlane:imm11", Exec::Any),
    ("readlane:imm13", Exec::Any),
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
    ("addtid:ds_write_addtid_b32:off0=0:off1=1:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_write_addtid_b32:off0=0:off1=2:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_write_addtid_b32:off0=0:off1=5:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_write_addtid_b32:off0=0:off1=6:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_write_addtid_b32:off0=0:off1=10:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=0:off1=1:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=0:off1=2:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=0:off1=5:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=0:off1=6:m0 0|128|256 only", Exec::Any),
    ("addtid:ds_read_addtid_b32:off0=0:off1=10:m0 0|128|256 only", Exec::Any),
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

/// The M0 values the addtid forms were measured with.
const M0_MEASURED: [u32; 3] = [0, 128, 256];

/// What `scan` found in a program.
#[derive(Debug, Default, Eq, PartialEq)]
pub(crate) struct Scan {
    /// The first cross-lane form not proven where it stands, as its key (with `@exec_not_full` where it holds under a
    /// full EXEC only and the scan cannot show one, `@wave32` for a wave32 program: the probe ran wave64, `@m0_unknown`,
    /// `@m0_not_measured` and `@outside_lds` for an addtid form, `@slot_unproven` for a lane read of a spill slot).
    pub refused: Option<String>,
    /// The pcs of the `v_readfirstlane_b32` sites that stand where EXEC is not known full, in a wave64 program whose group
    /// is a multiple of 64 threads. Each is proven by how the translation reads it (`first_lane_unproven`), not by the scan.
    pub first_lane: Vec<u32>,
}

/// The value an operand code gives as an inline constant (guide Table 10: 128 to 192 are 0 to 64, 193 to 208 are -1 to
/// -16) or the literal dword; None for a register.
fn constant_of(op: u16, lit: Option<u32>) -> Option<u32> {
    match op {
        128..=192 => Some(u32::from(op - 128)),
        193..=208 => Some((-i32::from(op - 192)) as u32),
        255 => lit,
        _ => None,
    }
}

/// What the scan knows of M0 after `i`: `s_movk_i32 m0, K` (sign-extended) and `s_mov_b32 m0, constant` set it; any other
/// instruction that may write SGPR 124 (a scalar ALU or scalar memory destination covering it, a lane read, a compare or
/// carry with a scalar destination, `s_movrel*`) clears it.
fn m0_after(i: &Inst, m0: Option<u32>) -> Option<u32> {
    let name = i.base_name();
    let hits = |d: u16| d + 1 >= OP_M0 && d <= OP_M0;
    match i.enc {
        Enc::Sopk if i.sdst() == OP_M0 => (name == Some("s_movk_i32")).then(|| i.simm16() as i16 as i32 as u32),
        Enc::Sop1 if i.sdst() == OP_M0 && name == Some("s_mov_b32") => constant_of(i.ssrc0(), i.lit),
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => (name.is_none() || hits(i.sdst()) || name.is_some_and(|n| n.starts_with("s_movrel"))).then_some(None).unwrap_or(m0),
        Enc::Smem => (i.sdst() <= OP_M0 && i.sdst() + 15 >= OP_M0).then_some(None).unwrap_or(m0),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            let n = name.unwrap_or("");
            let sgpr_dst = name.is_none()
                || (n.starts_with("v_readlane") || n.starts_with("v_readfirstlane") || n.starts_with("v_cmp")) && hits(i.vdst())
                || (i.enc == Enc::Vop3 && hits(i.sdst()))
                || i.sdwa_sdst().is_some_and(hits);
            if sgpr_dst { None } else { m0 }
        }
        _ => m0,
    }
}

/// Whether `i` may write VGPR `v` (any lane). Conservative: a destination of unknown width counts at its widest, and an
/// instruction that cannot be told apart counts as a write.
fn writes_vgpr(i: &Inst, v: u16) -> bool {
    let covers = |d: u16, w: u16| d <= v && v < d + w;
    let Some(name) = i.base_name() else {
        return !matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem | Enc::Exp);
    };
    match i.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk | Enc::Sopc | Enc::Sopp | Enc::Smem | Enc::Exp | Enc::Vopc => false,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p => {
            // The compares and lane reads write an SGPR; v_writelane writes one lane (the caller handles a constant lane).
            if name.starts_with("v_cmp") || name.starts_with("v_readlane") || name.starts_with("v_readfirstlane") {
                return false;
            }
            if name.starts_with("v_movrel") || name.starts_with("v_swap") {
                return true;
            }
            if name == "v_writelane_b32" {
                return i.vdst() == v;
            }
            covers(i.vdst(), if name.contains("64") || name.contains("qsad") { 4 } else { 1 })
        }
        Enc::Vintrp => covers(i.vdst(), 1),
        Enc::Ds => !(name.contains("write") || name.contains("store")) && covers(i.vdst(), 4),
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => !name.contains("store") && covers(i.vdst(), 5),
    }
}

/// The control flow of a program: its basic blocks (by first instruction) and their successors, for the slot proof.
struct Flow<'a> {
    insts: &'a [Inst],
    starts: Vec<usize>,
    succ: Vec<Vec<usize>>,
    /// A jump to a register or a call: the successors are not known.
    indirect: bool,
}

impl<'a> Flow<'a> {
    fn new(insts: &'a [Inst]) -> Self {
        let n = insts.len();
        let index: std::collections::HashMap<u32, usize> = insts.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
        let mut starts = BTreeSet::new();
        starts.insert(0usize);
        for (k, i) in insts.iter().enumerate() {
            if let Some(t) = i.branch_target() {
                starts.extend(index.get(&t).copied());
                if k + 1 < n {
                    starts.insert(k + 1);
                }
            }
            if i.is_endpgm() && k + 1 < n {
                starts.insert(k + 1);
            }
        }
        let starts: Vec<usize> = starts.into_iter().collect();
        let at: std::collections::HashMap<usize, usize> = starts.iter().enumerate().map(|(b, &s)| (s, b)).collect();
        let exit = starts.len();
        let succ = (0..starts.len()).map(|b| {
            let end = starts.get(b + 1).copied().unwrap_or(n);
            let last = &insts[end - 1];
            if last.is_endpgm() {
                return vec![exit];
            }
            let next = if end < n { at[&end] } else { exit };
            match last.branch_target() {
                Some(t) => {
                    let mut v = vec![index.get(&t).map_or(exit, |j| at[j])];
                    if last.name() != Some("s_branch") {
                        v.push(next);
                    }
                    v.dedup();
                    v
                }
                None => vec![next],
            }
        }).collect();
        let indirect = insts.iter().any(|i| i.base_name().is_some_and(|n| ["s_setpc", "s_swappc", "s_cbranch_fork", "s_cbranch_join", "s_call"].iter().any(|p| n.starts_with(p))));
        Self { insts, starts, succ, indirect }
    }

    /// Whether, at `insts[k]`, lane `lane` of VGPR `v` holds what the last `v_writelane_b32 v, s, lane` (a constant lane) wrote
    /// on every path from the start of the program: such a write is on every path, and no other instruction that may
    /// write `v` follows it (a constant-lane write to another lane of `v` does not touch this one). The translation keeps
    /// that write's value in a slot per (v, lane) and `v_readlane_b32` of the lane reads the slot (`T::lane_slots`).
    /// Guide section 12.12: V_WRITELANE_B32 "ignores exec mask" and writes the lane, V_READLANE_B32 reads it.
    fn slot_clean(&self, k: usize, v: u16, lane: u32) -> bool {
        if self.indirect {
            return false;
        }
        let nb = self.starts.len();
        let end = |b: usize| self.starts.get(b + 1).copied().unwrap_or(self.insts.len());
        // The write itself makes the state true; any other write to `v` makes it false.
        let step = |state: bool, i: &Inst| -> bool {
            if let Some((true, d, l)) = i.const_lane_op() {
                if d == v {
                    return if l == lane { true } else { state };
                }
                return state;
            }
            if writes_vgpr(i, v) { false } else { state }
        };
        let out_of = |b: usize, state_in: bool| self.insts[self.starts[b]..end(b)].iter().fold(state_in, |s, i| step(s, i));
        let mut preds = vec![Vec::new(); nb + 1];
        for (b, ss) in self.succ.iter().enumerate() {
            for &t in ss {
                preds[t].push(b);
            }
        }
        // The state at the start of each block: true where every path in has it (start: nothing written yet).
        let mut ins = vec![true; nb];
        ins[0] = false;
        let mut outs: Vec<bool> = (0..nb).map(|b| out_of(b, ins[b])).collect();
        loop {
            let mut changed = false;
            for b in 1..nb {
                let all = preds[b].iter().all(|&p| outs[p]);
                if all != ins[b] {
                    ins[b] = all;
                    outs[b] = out_of(b, all);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let b = self.starts.partition_point(|&s| s <= k) - 1;
        self.insts[self.starts[b]..k].iter().fold(ins[b], |s, i| step(s, i))
    }
}

/// Scans `insts` (a program of a group of `group_threads` threads with `lds_bytes` of LDS) for cross-lane forms and
/// checks each against `PROVEN` and the facts the scan knows where it stands.
pub(crate) fn scan(insts: &[Inst], wave64: bool, group_threads: u64, lds_bytes: u64) -> Scan {
    let targets: HashSet<u32> = insts.iter().filter_map(|i| i.branch_target()).collect();
    let slots: HashSet<(u16, u32)> = insts.iter().filter_map(|i| i.const_lane_op()).filter(|&(w, _, _)| w).map(|(_, v, l)| (v, l)).collect();
    let flow = (!slots.is_empty()).then(|| Flow::new(insts));
    let mut full = wave64 && group_threads % 64 == 0;
    let mut exec_eq: Option<u16> = None;
    let mut m0: Option<u32> = None;
    let mut prev_cmpx = false;
    let mut first_lane = Vec::new();
    let refuse = |why: String| Scan { refused: Some(why), first_lane: Vec::new() };
    for (k, i) in insts.iter().enumerate() {
        if targets.contains(&i.pc) {
            full = false;
            exec_eq = None;
            m0 = None;
        }
        if let Some(key) = form(i) {
            if prev_cmpx && key.starts_with("permlane") {
                return refuse(format!("{key}@after_cmpx"));
            }
            if !wave64 {
                return refuse(format!("{key}@wave32"));
            }
            // A lane read of a lane some `v_writelane_b32` writes with a constant lane (a spilled SGPR) reads the translation's
            // slot for it, not the wave's lane: proven where the write is the lane's last (`Flow::slot_clean`).
            let slot = i.const_lane_op().filter(|&(w, v, l)| !w && slots.contains(&(v, l)));
            if let Some((_, v, l)) = slot {
                if !flow.as_ref().is_some_and(|f| f.slot_clean(k, v, l)) {
                    return refuse(format!("{key}@slot_unproven"));
                }
            } else {
                match PROVEN.iter().find(|(p, _)| *p == key) {
                    None => return refuse(key),
                    Some((_, Exec::Full)) if !full => {
                        // A first-lane read in a whole-wave group is decided by the translation's own path.
                        if key == "readfirstlane" && wave64 && group_threads % 64 == 0 {
                            first_lane.push(i.pc);
                        } else {
                            return refuse(format!("{key}@exec_not_full"));
                        }
                    }
                    Some(_) => {}
                }
            }
            // ds_{write,read}_addtid_b32 address M0[15:0] + {OFFSET1, OFFSET0} + TID * 4 (guide section 12.13): M0 must be a
            // value measured, and the group's 64 lanes' words inside the program's LDS.
            if key.starts_with("addtid:") {
                let Some(m) = m0 else { return refuse(format!("{key}@m0_unknown")) };
                if !M0_MEASURED.contains(&m) {
                    return refuse(format!("{key}@m0_not_measured"));
                }
                let off = u64::from(i.ds_offset1()) << 8 | u64::from(i.ds_offset0());
                if u64::from(m) + off + 256 > lds_bytes {
                    return refuse(format!("{key}@outside_lds"));
                }
            }
        }
        prev_cmpx = i.base_name().is_some_and(|n| n.starts_with("v_cmpx"));
        m0 = m0_after(i, m0);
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
    Scan { refused: None, first_lane }
}

/// The first `v_readfirstlane_b32` of `sites` (`Scan::first_lane`) whose translation does not read the first active lane
/// of the whole wave exactly as the guide defines it (section 12.8: "Lane# = FindFirst1fromLSB(exec) (Lane# = 0 if exec is
/// zero)"), as its key. `report` is `rdna::translate::Output::first_lane`. Only the exchange path is proven for every EXEC:
/// the probe equals the guide on all 77 patterns at 32-lane subgroups (what the engine asks of the pipeline), in a uniform
/// block of a 64-thread group; a path that reads only a subgroup, the invocation's own value or an append's leader is not.
pub(crate) fn first_lane_unproven(sites: &[u32], report: &[(u32, FirstLane)]) -> Option<String> {
    for &pc in sites {
        let mut seen = false;
        for (_, how) in report.iter().filter(|(at, _)| *at == pc) {
            seen = true;
            let name = match how {
                FirstLane::Exchange => continue,
                FirstLane::OneSubgroup => "one_subgroup",
                FirstLane::SubgroupWaves => "subgroup_waves",
                FirstLane::SubgroupOnly => "subgroup_only",
                FirstLane::Leader => "append_result",
                FirstLane::Own => "own_lane",
            };
            return Some(format!("readfirstlane@{name}"));
        }
        if !seen {
            return Some("readfirstlane@path_unreported".into());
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

    /// The scan's verdict as the older tests state it: the key refused, `readfirstlane@exec_not_full` for a first-lane
    /// site left to the translation's path, None when proven.
    fn unproven_cross_lane(insts: &[Inst], wave64: bool, threads: u64) -> Option<String> {
        let s = scan(insts, wave64, threads, 1 << 16);
        s.refused.or_else(|| (!s.first_lane.is_empty()).then(|| "readfirstlane@exec_not_full".to_string()))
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
        let addtid = |off: u32| with(asm::sop1("s_mov_b32", M0, 128), asm::ds("ds_read_addtid_b32", 0, 0, 1, off, 0));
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


    /// `op v1, dpp(v1), v1` (the reduction shape: the destination, the DPP source and the second operand one register).
    fn dpp_in_place(name: &str, ctrl: u32, bc: u32) -> Vec<u32> {
        asm::vop2_dpp(name, 1, 1, 1, ctrl, bc, 0, 0xF, 0xF)
    }

    #[test]
    fn the_add_forms_measured_are_proven_under_the_exec_their_probe_held_for() {
        let orn2 = |body: Vec<u32>| with(asm::sop1("s_orn2_saveexec_b64", VCC, EXEC), body);
        let partial = |body: Vec<u32>| with(asm::sop1("s_mov_b64", EXEC, VCC), body);
        // row_shr:1 with bound_ctrl 0 holds under a full EXEC only (the write is skipped where the source lane is off).
        for name in ["v_add_f32", "v_add_u32"] {
            assert_eq!(unproven_cross_lane(&decode(&orn2(dpp_in_place(name, 0x111, 0))), true, 8), None, "{name}");
            let key = format!("dpp16:{name}:0x111:bc0:fi0:bank f:row f:alias d=s0,d=s1,s0=s1@exec_not_full");
            assert_eq!(unproven_cross_lane(&decode(&partial(dpp_in_place(name, 0x111, 0))), true, 8).as_deref(), Some(key.as_str()), "{name}");
        }
        // quad_perm [1,0,3,2] with bound_ctrl 1 holds under every EXEC.
        assert_eq!(unproven_cross_lane(&decode(&partial(dpp_in_place("v_add_f32", 0xb1, 1))), true, 8), None);
        // Not measured: the carry add (it writes VCC), row_shr:3, the same add with bound_ctrl 1 on row_shr.
        let addc = partial(asm::vop2_dpp("v_addc_co_u32", 1, 1, 5, 0xb1, 1, 0, 0xF, 0xF));
        assert_eq!(unproven_cross_lane(&decode(&addc), true, 8).as_deref(), Some("dpp16:v_addc_co_u32:0xb1:bc1:fi0:bank f:row f:alias d=s0"));
        assert!(unproven_cross_lane(&decode(&orn2(dpp_in_place("v_add_f32", 0x113, 0))), true, 8).is_some());
        assert!(unproven_cross_lane(&decode(&orn2(dpp_in_place("v_add_f32", 0x111, 1))), true, 8).is_some());
    }

    #[test]
    fn an_addtid_form_needs_a_known_measured_m0_and_words_inside_the_lds() {
        let addtid = |head: Vec<u32>| with(head, asm::ds("ds_write_addtid_b32", 0, 1, 0, 0, 6));
        let m0_is = |value: u32| asm::sopk("s_movk_i32", M0, value);
        // offset1 6 is 1536 bytes: 64 lanes' words end at M0 + 1536 + 256.
        assert_eq!(scan(&decode(&addtid(m0_is(0))), true, 64, 2048), Scan::default());
        assert_eq!(scan(&decode(&addtid(m0_is(0))), true, 64, 1792), Scan::default());
        let key = "addtid:ds_write_addtid_b32:off0=0:off1=6:m0 0|128|256 only";
        assert_eq!(scan(&decode(&addtid(m0_is(0))), true, 64, 1791).refused, Some(format!("{key}@outside_lds")));
        assert_eq!(scan(&decode(&addtid(m0_is(128))), true, 64, 2048).refused, None);
        assert_eq!(scan(&decode(&addtid(m0_is(4))), true, 64, 2048).refused, Some(format!("{key}@m0_not_measured")));
        // M0 never set, set from an SGPR, set then overwritten by a lane read, or set before a branch target: unknown.
        assert_eq!(scan(&decode(&addtid(vec![])), true, 64, 2048).refused, Some(format!("{key}@m0_unknown")));
        assert_eq!(scan(&decode(&addtid(asm::sop1("s_mov_b32", M0, 5))), true, 64, 2048).refused, Some(format!("{key}@m0_unknown")));
        let lane_read = [m0_is(0), asm::vop3("v_readlane_b32_e64", 124, v(1), k(31), 0, 0)].concat();
        assert_eq!(scan(&decode(&addtid(lane_read)), true, 64, 2048).refused, Some(format!("{key}@m0_unknown")));
        let target = [m0_is(0), asm::sopp("s_cbranch_execz", 0)].concat();
        assert_eq!(scan(&decode(&addtid(target)), true, 64, 2048).refused, Some(format!("{key}@m0_unknown")));
        // A write to another SGPR leaves it; s_mov_b32 m0 from an inline constant sets it.
        assert_eq!(scan(&decode(&addtid([m0_is(0), asm::sop1("s_mov_b32", 5, 7)].concat())), true, 64, 2048).refused, None);
        assert_eq!(scan(&decode(&addtid(asm::sop1("s_mov_b32", M0, k(0)))), true, 64, 2048).refused, None);
        // An offset not listed is refused by its key as before.
        let off = with(m0_is(0), asm::ds("ds_write_addtid_b32", 0, 1, 0, 0, 3));
        assert_eq!(scan(&decode(&off), true, 64, 2048).refused.as_deref(), Some("addtid:ds_write_addtid_b32:off0=0:off1=3:m0 0|128|256 only"));
    }

    #[test]
    fn a_lane_read_of_a_spilled_lane_is_proven_only_where_its_write_is_the_last_to_the_vgpr() {
        let write = |vgpr: u32, lane: u32| asm::vop3("v_writelane_b32_e64", vgpr, 0, k(lane), 0, 0);
        let read = |vgpr: u32, lane: u32| asm::vop3("v_readlane_b32_e64", 1, v(vgpr), k(lane), 0, 0);
        // No write to the lane in the program: the translation reads the wave's lane (measured for 0, 1, 6, 11, 13, 17, 31, 40, 63).
        for lane in [0, 1, 6, 11, 13, 17, 31, 40, 63] {
            assert_eq!(scan(&decode(&with(vec![], read(26, lane))), true, 64, 0), Scan::default(), "{lane}");
        }
        assert_eq!(scan(&decode(&with(vec![], read(26, 5))), true, 64, 0).refused.as_deref(), Some("readlane:imm5"));
        // A write of the lane before the read, with other lanes of the same VGPR written between: the slot holds the value.
        let spill = [write(26, 13), write(26, 2), read(26, 13).clone()].concat();
        assert_eq!(scan(&decode(&with(vec![], spill)), true, 64, 0), Scan::default());
        // Any other write to the VGPR in between (a VALU result, a load, a lane written by an SGPR lane number): not proven.
        for between in [asm::vop1("v_mov_b32", 26, v(3)), asm::buffer("buffer_load_dword", 26, 2, 0, true, 0), asm::vop3("v_writelane_b32_e64", 26, 0, 4, 0, 0)] {
            let p = [write(26, 13), between.clone(), read(26, 13)].concat();
            assert_eq!(scan(&decode(&with(vec![], p)), true, 64, 0).refused.as_deref(), Some("readlane:imm13@slot_unproven"), "{between:x?}");
        }
        // A write to another VGPR or after the read does not matter.
        let p = [write(26, 13), asm::vop1("v_mov_b32", 25, v(3)), read(26, 13), asm::vop1("v_mov_b32", 26, v(3))].concat();
        assert_eq!(scan(&decode(&with(vec![], p)), true, 64, 0), Scan::default());
        // The read before any write, and a write on one branch only: not proven.
        let before = [read(26, 13), write(26, 13)].concat();
        assert_eq!(scan(&decode(&with(vec![], before)), true, 64, 0).refused.as_deref(), Some("readlane:imm13@slot_unproven"));
        let one_way = [asm::sopp("s_cbranch_execz", 2), write(26, 13), read(26, 13)].concat();
        assert_eq!(scan(&decode(&with(vec![], one_way)), true, 64, 0).refused.as_deref(), Some("readlane:imm13@slot_unproven"));
        // A write on both paths into the read is a write on every path.
        let both = [asm::sopp("s_cbranch_execz", 3), write(26, 13), asm::sopp("s_branch", 2), write(26, 13), read(26, 13)].concat();
        assert_eq!(scan(&decode(&with(vec![], both)), true, 64, 0), Scan::default());
    }

    #[test]
    fn a_first_lane_read_is_proven_where_exec_is_not_known_by_the_path_the_translation_took() {
        let after = with(asm::sop1("s_mov_b64", EXEC, VCC), asm::vop1("v_readfirstlane_b32", 7, v(3)));
        let at = decode(&after).iter().find(|i| i.base_name() == Some("v_readfirstlane_b32")).unwrap().pc;
        let found = scan(&decode(&after), true, 64, 0);
        assert_eq!(found, Scan { refused: None, first_lane: vec![at] });
        assert_eq!(first_lane_unproven(&found.first_lane, &[(at, FirstLane::Exchange)]), None);
        assert_eq!(first_lane_unproven(&found.first_lane, &[(at, FirstLane::Exchange), (at, FirstLane::Exchange)]), None);
        for (how, name) in [(FirstLane::OneSubgroup, "one_subgroup"), (FirstLane::SubgroupWaves, "subgroup_waves"), (FirstLane::SubgroupOnly, "subgroup_only"),
            (FirstLane::Leader, "append_result"), (FirstLane::Own, "own_lane")] {
            assert_eq!(first_lane_unproven(&found.first_lane, &[(at, how)]), Some(format!("readfirstlane@{name}")));
        }
        assert_eq!(first_lane_unproven(&found.first_lane, &[(at, FirstLane::Exchange), (at, FirstLane::Own)]).as_deref(), Some("readfirstlane@own_lane"));
        assert_eq!(first_lane_unproven(&found.first_lane, &[]).as_deref(), Some("readfirstlane@path_unreported"));
        assert_eq!(first_lane_unproven(&found.first_lane, &[(at + 4, FirstLane::Exchange)]).as_deref(), Some("readfirstlane@path_unreported"));
        // A group that is not a whole number of waves, or a wave32 program, is refused by the scan itself.
        assert_eq!(scan(&decode(&after), true, 40, 0).refused.as_deref(), Some("readfirstlane@exec_not_full"));
        assert_eq!(scan(&decode(&after), false, 64, 0).refused.as_deref(), Some("readfirstlane@wave32"));
        // Under a known full EXEC the form is proven as measured and nothing is left to the translation.
        assert_eq!(scan(&decode(&with(vec![], asm::vop1("v_readfirstlane_b32", 7, v(3)))), true, 64, 0), Scan::default());
    }

    #[test]
    #[ignore]
    fn scan_tmp() {
        let dirs = std::env::var("SCAN_DIRS").unwrap();
        for d in dirs.split(';') {
            for sh in super::super::compute::read_shapes(std::path::Path::new(d)).unwrap() {
                let regs = super::super::compute::ComputeRegs::read(&sh.capture.header).unwrap();
                let threads = u64::from(regs.num_thread[0]) * u64::from(regs.num_thread[1]) * u64::from(regs.num_thread[2]);
                let insts = rdna::decode_program(&sh.capture.code).unwrap();
                let r = scan(&insts, sh.wave64, threads, u64::from(regs.lds_dwords()) * 4);
                println!("SCAN {:016x} thr {} lds {} {:?}", sh.capture.code_hash, threads, regs.lds_dwords(), r);
            }
        }
    }
}
