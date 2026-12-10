//! The cross-lane forms the native compute store accepts, as rules over every value of the fields they read, and the check
//! that refuses the rest by name.
//!
//! Called by `compute::lower` before the program is lowered: a form not proven where it stands is refused
//! `cross_lane_unproven:<key>@<reason>`. (The old core's per-lane list no longer decides this: it is a speed mode of the old
//! core, not a statement about what the translator computes.)
//!
//! A guest wave reads other lanes through DPP, permlanes, lane reads and the LDS lane-address forms. The translator emulates
//! each lane as one invocation. A form is accepted when what the translation computes for it equals what the RDNA2 ISA guide
//! defines, for every value of the fields the form reads and the EXEC state the scan knows at that point. Three facts carry the
//! proof (each is in the code the translator emits, `rdna::translate`):
//! - Every source it reads is read before any destination is written, so the register aliasing among destination, DPP source
//!   and second operand does not matter.
//! - A DPP or permlane fetch is a Vulkan subgroup shuffle; the translator emits one only where the invocation is executing
//!   together with the others (a block `rdna::uniform` calls uniform, else it warns, and a warning is a refusal in
//!   `compute::lower`), and reads zero from a lane that is not executing. (Vulkan spec, "Shader Execution" and the group
//!   operations: the value read from an invocation that is not active in the shuffle is undefined, which is why the
//!   translator reads it through a ballot.) The guide gives an EXEC-off source lane FI = 0: zero, FI = 1: the VGPR's value.
//! - Lane numbers (`Spec::lane_identity`, `rdna::translate::T::identity`): the guest's thread index in its group is
//!   `SubgroupId * 32 + SubgroupLocalInvocationId`, its lane in its wave is that index mod the wave size, and its thread
//!   ids are cut from it; the pipeline has 32-lane full subgroups and one row of threads as its local size (Vulkan spec,
//!   REQUIRE_FULL_SUBGROUPS, required subgroup size, SubgroupId, SubgroupLocalInvocationId; quoted in the translator). No
//!   relation between `LocalInvocationIndex` and `SubgroupLocalInvocationId` is used, so nothing here rests on a card's
//!   behaviour; a card that cannot create such a pipeline refuses the program by name (`lane_identity_device`). A group
//!   that is not a whole number of 32-lane subgroups runs padded (`Spec::lane_pad`, `compute::lower_with`): its workgroup is
//!   declared with the thread count rounded up to the next multiple of 32, so every subgroup is whole (REQUIRE_FULL_SUBGROUPS),
//!   and the invocations past the group start with their guest EXEC bit 0, as the work-item valid mask starts the last wave
//!   (ISA 3.12.1, Table 6). Their thread ids lie past the group; the lane numbering of the others is the one above. A read of a
//!   lane that has no work-item, by a lane select the code does not fix, returns 0 (`T::wave_read`).
//!
//! The rules, by form (guide sections in brackets; RDNA2 ISA reference guide, AMD, 30 November 2020):
//! - DPP16 on a VOP1 or VOP2 op, any op (6.9; 13.3.9, Table 90 and 91): control `quad_perm` (0x000-0x0FF), `row_shl`
//!   (0x101-0x10F), `row_shr` (0x111-0x11F), `row_ror` (0x121-0x12F), `row_mirror` (0x140), `row_half_mirror` (0x141); any
//!   BANK_MASK and ROW_MASK (they gate the destination write only); FI and BC as follows. A source lane inside the row that is
//!   not in EXEC reads 0 with FI 0 and the VGPR with FI 1; BC 0 skips the write where the source is outside the row. Where
//!   the source is outside the row and BC is 1 the guide says "write" and gives no value; the value is 0 (LLVM AMDGPU modifier
//!   syntax, `bound_ctrl`: "Accessing data from an invalid lane will return zero."), under every EXEC (the translation selects
//!   0 where the source is outside the row before it looks at EXEC; `dpp16`), counted by the census row `dpp_bc1_zero`.
//!   With FI 0 and BC 0 the translator skips the write where the source lane is in the row but off, and the guide writes 0
//!   there: those hold under a full EXEC only (`Exec::Full`); with BC 1 (inside-the-row controls) or FI 1 they hold under every
//!   EXEC (FI 1 where every row of the group is whole, else a source lane may not exist: `@partial_row`). Controls the guide
//!   does not list (0x100, 0x110, 0x120, 0x130-0x13F, 0x142-0x14F, 0x170-0x1FF) are refused `@ctrl_not_in_guide`; `row_share`
//!   (0x150-0x15F) and `row_xmask` (0x160-0x16F) are not in this guide, they are taken from the LLVM AMDGPU modifier syntax document
//!   (see `dpp16_in_row`) and hold like the other in-row controls. Source modifiers (abs, neg: the value read
//!   for an off lane and the modifier's order are not given) `@modifiers`. A compare (VOPC) writes a lane mask: `@encoding`.
//!   A carry form writes VCC from the lanes the write enables cover: only where the control stays inside the row and the
//!   masks are 0xF (`@carry_under_dpp`).
//! - DPP8 (6.9; 13.3.10, Table 92): any lane selects; FI 1 (src0 code 234) reads an off source's VGPR under every EXEC;
//!   without FI the guide gives no value for an off source: full EXEC only.
//! - `v_permlane16_b32` and `v_permlanex16_b32` (12.12): any constant lane selects (an inline constant or a literal; an
//!   SGPR is a scalar value too: one value for the wave; EXEC and other special codes are `@lanesel_not_scalar`), FI (OP_SEL[0]) 1 under every EXEC, FI 0 under a full EXEC. Not directly after a
//!   `v_cmpx` (6.10): `@after_cmpx`. Modifiers must be zero (12.12).
//! - `v_readlane_b32` (12.12): a constant lane (an inline constant or a literal) or an SGPR lane (whole waves only), lane =
//!   S1 mod the wave size, "Ignores exec mask": every EXEC. Not where the lane has no work-item in the group's last wave
//!   (`@lane_absent`). Spill slots: see `Flow::slot_clean`.
//! - `v_readfirstlane_b32` (12.8): the first set EXEC lane, lane 0 if EXEC is 0, "Ignores exec mask for the access". Proven
//!   by how the translation read it (`first_lane_unproven`): the exchange path (both halves of a wave64) and the one-subgroup
//!   path (a wave32, or a group of at most 32 threads) are exact for every EXEC and group size; the own-lane, subgroup-only,
//!   subgroup-waves and append-leader paths are not.
//! - `ds_write_addtid_b32` and `ds_read_addtid_b32` (12.13): LDS address M0[15:0] + {OFFSET1, OFFSET0} + TID * 4. Any
//!   offset; M0 a constant the scan follows (`m0_after`) of at most 0xFFFF (the translation adds all of M0); the address
//!   4-aligned; every existing lane's word inside the program's LDS. Every EXEC.
//! - `ds_swizzle_b32` (12.13.1), `ds_permute_b32` and `ds_bpermute_b32` (10.4.4, 12.13): every lane read stays inside the
//!   32 lanes the lane is in (a wave64's halves are independent, 10.4.4), which is one Vulkan subgroup. The swizzle takes
//!   every offset mode the guide defines: FFT, rotate, quad and the and/or/xor mask. Rotate with a nonzero mask takes the
//!   pseudocode, `j = (i & mask) | ((i + rotate) & ~mask)` kept in the lane's half (the guide's rotate examples with a nonzero
//!   mask differ from its pseudocode, which is its formal text; census row `swizzle_rotate_pseudocode`). The permutes take any index, offset1 zero
//!   (`@offset1_not_defined`). A group that is not a whole number of subgroups is padded to whole subgroups (above): the lanes
//!   past the group are lanes with EXEC off, which an exchange reads as 0 and does not write. Every EXEC: an
//!   off source lane reads 0 and an off lane is not written (the translation, `permute_exact`, `swizzle_exact`).
//!
//! The scan keeps three facts: whether EXEC is known all ones (the work-items of every wave exist and are on), which SGPR pair
//! EXEC is known equal to, and M0. Full holds at the program start of a program whose group is a whole number of waves (guide
//! section 3.12.1, Table 6: EXEC starts as the work-item valid mask), after `s_mov_b64 exec, -1` (wave64) or
//! `s_mov_b32 exec_lo, -1` (wave32), and after `s_orn2_saveexec_b64 *, exec` or `s_orn2_saveexec_b32 *, exec_lo`
//! (section 12.3, S_ORN2_SAVEEXEC: "D.u64 = EXEC; EXEC = S0.u64 | ~EXEC" gives all ones whatever EXEC was; the upper half of EXEC is
//! ignored for a wave32, section 2.1). The pair fact is set by `s_mov_b64 exec, X` (X an even SGPR pair, VCC or a TTMP pair)
//! and says EXEC equals X (operand codes: guide Table 10); then `s_orn2_saveexec_b64 *, X` computes X | ~X, all ones. The
//! pair fact is dropped at a branch target, at any other EXEC write, and at any instruction that may write X or X+1. A group
//! that is not a whole number of waves has lanes without work-items in its last wave, which a hardware EXEC of all ones
//! would turn on and the translation does not have: its EXEC is never known full.

mod uniform_src;

use rdna::translate::FirstLane;
use rdna::{Enc, Ext, Inst, OP_M0, OP_VGPR0};
use std::collections::{BTreeSet, HashSet};

/// Where a form holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Need {
    /// Under every EXEC.
    Any,
    /// Under a full EXEC only.
    Full,
    /// Where the translation's own path is the proven one (`first_lane_unproven`).
    Path,
}

/// The group a program runs in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Group {
    pub wave64: bool,
    /// Threads in the group.
    pub threads: u64,
    pub lds_bytes: u64,
}

impl Group {
    fn wave(&self) -> u64 {
        if self.wave64 { 64 } else { 32 }
    }

    /// Every wave of the group has all its lanes (each lane a work-item).
    fn whole_waves(&self) -> bool {
        self.threads % self.wave() == 0
    }
}

/// Whether a DPP16 control's source lane is always inside the row (Some(true)), may fall outside it (Some(false): the
/// shifts), or the control is not defined by a source we hold (None). The guide's table 91 lists 0x000-0x0FF, 0x101-0x10F,
/// 0x111-0x11F, 0x121-0x12F, 0x140 and 0x141. `row_share:n` (0x150-0x15F) and `row_xmask:n` (0x160-0x16F) are defined by the
/// LLVM AMDGPU modifier syntax document (AMD's open compiler documentation, dpp16_ctrl, a reference not held here: row_share shares the value from the
/// specified lane with other lanes in the row, row_xmask fetches from the XOR of the current lane id and the specified lane id, operand 0 to
/// 15): the source lane is lane n of the row, or the lane in the row xor n, always inside the row.
fn dpp16_in_row(ctrl: u32) -> Option<bool> {
    match ctrl {
        0x000..=0x0FF | 0x121..=0x12F | 0x140 | 0x141 | 0x150..=0x16F => Some(true),
        0x101..=0x10F | 0x111..=0x11F => Some(false),
        _ => None,
    }
}

/// An op that writes a lane mask besides its VGPR (the carry forms of VOP2).
fn writes_carry(name: &str) -> bool {
    name.contains("_co_") || name.starts_with("v_addc") || name.starts_with("v_subb")
}

/// The VOP3 modifier bits (abs, clamp, neg, omod) as one number, 0 when none is set.
fn vop3_mods(i: &Inst) -> u32 {
    (i.w0 >> 8 & 7) | (i.w0 >> 15 & 1) << 3 | (i.w1 >> 29 & 7) << 4 | (i.w1 >> 27 & 3) << 7
}

/// The verdict on a cross-lane form: where it holds, or the refusal's key.
type Verdict = Result<Need, String>;

/// The form `i` is, if it is a cross-lane form (or an addtid form): its key and the verdict the rules above give it. The
/// scan adds the facts it alone knows (EXEC, M0, spill slots).
pub(crate) fn judge(i: &Inst, g: &Group) -> Option<(String, Verdict)> {
    let name = i.base_name()?;
    match i.ext {
        Ext::Dpp16(d) => {
            let (ctrl, fi, bc, mods, bank, row) = (d >> 8 & 0x1FF, d >> 18 & 1, d >> 19 & 1, d >> 20 & 0xF, d >> 24 & 0xF, d >> 28);
            let key = format!("dpp16:{ctrl:#x}:bc{bc}:fi{fi}:bank {bank:x}:row {row:x}");
            let why = |r: &str| Err(format!("{key}@{r}"));
            let verdict = (|| {
                if !matches!(i.enc, Enc::Vop1 | Enc::Vop2) {
                    return why("encoding");
                }
                if mods != 0 {
                    return why("modifiers");
                }
                let Some(in_row) = dpp16_in_row(ctrl) else { return why("ctrl_not_in_guide") };
                if writes_carry(name) && !(in_row && bank == 0xF && row == 0xF) {
                    return why("carry_under_dpp");
                }
                // FI 1 reads the VGPR of a source lane that is off: that lane must exist (a row of 16 whole).
                if fi == 1 {
                    return if g.threads % 16 == 0 { Ok(Need::Any) } else { why("partial_row") };
                }
                Ok(if bc == 1 { Need::Any } else { Need::Full })
            })();
            return Some((key, verdict));
        }
        Ext::Dpp8(_, fi) => {
            let key = format!("dpp8:fi{}", fi as u32);
            let why = |r: &str| Err(format!("{key}@{r}"));
            let verdict = if !matches!(i.enc, Enc::Vop1 | Enc::Vop2) {
                why("encoding")
            } else if writes_carry(name) {
                why("carry_under_dpp")
            } else if fi {
                if g.threads % 8 == 0 { Ok(Need::Any) } else { why("partial_group") }
            } else {
                Ok(Need::Full)
            };
            return Some((key, verdict));
        }
        _ => {}
    }
    match name {
        "v_readlane_b32" => {
            let c = constant_of(i.src(1), i.lit);
            let key = c.map_or_else(|| "readlane".to_string(), |c| format!("readlane:imm{}", u64::from(c) % g.wave()));
            let why = |r: &str| Err(format!("{key}@{r}"));
            let verdict = (|| {
                if vop3_mods(i) != 0 {
                    return why("modifiers");
                }
                if i.src(0) < OP_VGPR0 {
                    return why("source_not_vgpr");
                }
                // Lane is S1 mod the wave size (guide 12.12, V_READLANE_B32). An SGPR select is the wave's one value (SGPRs are
                // per wave, guide chapter 3) and the translation masks it as the guide does. Which lane it names is not known
                // here: in a group that is not a whole number of waves it may name a lane with no work-item, which the guide gives
                // no register value; the translation reads 0 there (`T::wave_read`), so the group needs no refusal for it.
                let Some(c) = c else {
                    return if !is_scalar(i.src(1)) { why("lane_not_scalar") } else { Ok(Need::Any) };
                };
                let lane = u64::from(c) % g.wave();
                // The last wave of a group that is not a whole number of waves has no work-item in the higher lanes.
                if !g.whole_waves() && lane >= g.threads % g.wave() {
                    return why("lane_absent");
                }
                Ok(Need::Any)
            })();
            Some((key, verdict))
        }
        "v_readfirstlane_b32" => {
            let key = "readfirstlane".to_string();
            let verdict = if i.src(0) < OP_VGPR0 { Err(format!("{key}@source_not_vgpr")) } else { Ok(Need::Path) };
            Some((key, verdict))
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            let x16 = name == "v_permlanex16_b32";
            let opsel = i.w0 >> 11 & 0xF;
            let key = format!("{}:fi{}", &name[2..name.len() - 4], opsel & 1);
            let why = |r: &str| Err(format!("{key}@{r}"));
            let verdict = (|| {
                if vop3_mods(i) != 0 {
                    return why("modifiers");
                }
                // OP_SEL[0] is FI and OP_SEL[1] is BC; the others are reserved (guide 12.12).
                if opsel & 0xC != 0 {
                    return why("opsel_reserved");
                }
                if i.src(0) < OP_VGPR0 {
                    return why("source_not_vgpr");
                }
                // The lane selects are "scalar values" (guide 12.12): an inline constant, a literal or an SGPR (one value for the wave).
                let scalar = |op: u16| constant_of(op, i.lit).is_some() || is_scalar(op);
                if !scalar(i.src(1)) || !scalar(i.src(2)) {
                    return why("lanesel_not_scalar");
                }
                if opsel & 1 == 1 {
                    // FI 1 reads the VGPR of a source lane that is off: that lane must exist (the row, or its partner row).
                    return if g.threads % if x16 { 32 } else { 16 } == 0 { Ok(Need::Any) } else { why("partial_row") };
                }
                Ok(Need::Full)
            })();
            Some((key, verdict))
        }
        "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" => {
            let off = i.ds_offset0() | (i.ds_offset1() << 8);
            let key = if name == "ds_swizzle_b32" { format!("{name}:{off:#x}") } else { name.to_string() };
            let why = |r: &str| Err(format!("{key}@{r}"));
            // Every lane read is inside the group of 32 lanes the lane belongs to, which is one Vulkan subgroup (header,
            // "Lane numbers"); a group that is not a whole number of subgroups runs padded to whole ones.
            let verdict = if name == "ds_swizzle_b32" {
                // Guide 12.13.1: every offset has a lane map (rotate with a mask takes the pseudocode, `rotate_with_mask`).
                Ok(Need::Any)
            } else if i.ds_offset1() != 0 {
                // Guide 10.4.4 adds offset0 to the index; 12.13 adds one OFFSET.
                why("offset1_not_defined")
            } else {
                Ok(Need::Any)
            };
            Some((key, verdict))
        }
        "ds_write_addtid_b32" | "ds_read_addtid_b32" => Some((format!("addtid:{name}:off0={}:off1={}", i.ds_offset0(), i.ds_offset1()), Ok(Need::Any))),
        _ => None,
    }
}

/// Whether `i` is a `ds_swizzle_b32` in rotate mode (offset 0xC000 to 0xDFFF, guide 12.13.1) with a nonzero mask (offset[4:0]):
/// the form whose lane map is the pseudocode's, `j = (i & mask) | ((i + rotate) & ~mask)`.
fn rotate_with_mask(i: &Inst) -> bool {
    i.base_name() == Some("ds_swizzle_b32") && {
        let off = i.ds_offset0() | (i.ds_offset1() << 8);
        (0xC000..0xE000).contains(&off) && off & 0x1F != 0
    }
}

/// Whether `i` is a DPP16 form with BC 1 whose control can name a source outside the row (the shifts): the lanes that fall
/// outside read 0 (LLVM `bound_ctrl`) and are written.
fn dpp_bc1_zero(i: &Inst) -> bool {
    matches!(i.ext, Ext::Dpp16(d) if d >> 19 & 1 == 1 && dpp16_in_row(d >> 8 & 0x1FF) == Some(false))
}

/// The sites of the two rules the census counts (`lanescensus`): `dpp_bc1_zero` and `swizzle_rotate_pseudocode`. One pass over
/// the instructions, at store build time.
pub(crate) fn rule_sites(insts: &[Inst]) -> (u32, u32) {
    insts.iter().fold((0, 0), |(a, b), i| (a + u32::from(dpp_bc1_zero(i)), b + u32::from(rotate_with_mask(i))))
}

/// Whether `i` writes EXEC (an explicit destination, a save-exec or wrexec form (`s_andn1_wrexec_b32/b64`,
/// `s_andn2_wrexec_b32/b64`), or a v_cmpx).
pub(self) fn writes_exec(i: &Inst) -> bool {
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

/// Whether `i` leaves EXEC all ones whatever it was: `s_mov_b64 exec, -1` (and for a wave32 `s_mov_b32 exec_lo, -1`; the upper
/// half of EXEC is ignored there, guide section 2.1) and `s_orn2_saveexec_b64 *, exec` (a wave32's `_b32` form with `exec_lo`);
/// and `s_orn2_saveexec_b64 *, X` where EXEC is known equal to the pair X (`exec_eq`): EXEC = X | ~X.
fn sets_exec_full(i: &Inst, exec_eq: Option<u16>, wave64: bool) -> bool {
    match (i.enc, i.base_name()) {
        (Enc::Sop1, Some("s_mov_b64")) => i.sdst() == 126 && i.ssrc0() == 193,
        (Enc::Sop1, Some("s_mov_b32")) => !wave64 && i.sdst() == 126 && i.ssrc0() == 193,
        (Enc::Sop1, Some("s_orn2_saveexec_b64")) => i.ssrc0() == 126 || exec_eq == Some(i.ssrc0()),
        (Enc::Sop1, Some("s_orn2_saveexec_b32")) => !wave64 && i.ssrc0() == 126,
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
        // An SDWA compare writes the pair its SD field names (SD = 0: VCC, 1: the SDST SGPR; RDNA2 ISA 13.3, Table 89, SDWAB); the others write VCC.
        Enc::Vopc => match i.ext {
            Ext::Sdwa(_) => hits(i.sdwa_sdst().unwrap_or(106)),
            _ => vcc,
        },
        Enc::Vop3 | Enc::Vop3p => {
            i.base_name().is_none()
                || ((name.starts_with("v_cmp") || name.starts_with("v_readlane") || name.starts_with("v_readfirstlane")) && hits(i.vdst()))
                || (i.is_vop3b() && hits((i.w0 >> 8 & 0x7F) as u16))
        }
        _ => false,
    }
}

/// Whether operand code `op` is a scalar register read as a value: an SGPR (0 to 105), VCC (106, 107), a TTMP (108 to 123) or M0
/// (124) (guide Table 10). Not EXEC, SCC and the other special codes.
fn is_scalar(op: u16) -> bool {
    op <= 124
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

/// Dwords a VALU instruction writes at its VDST: an upper bound (RDNA2 ISA guide chapter 12: the 64-bit forms write two,
/// `v_mqsad_u32_u8` four; a conversion from a 64-bit type writes one, which the bound covers).
pub(self) fn valu_dwords(name: &str) -> u16 {
    if name.contains("mqsad_u32") {
        4
    } else if name.contains("64") || name.contains("qsad_pk") {
        2
    } else {
        1
    }
}

/// Dwords a load or an atomic that returns writes at VDST (an upper bound): the components its name gives (`x2`, `x3`, `x4`,
/// `xy`, `xyz`, `xyzw`, `b64`, `b96`, `b128`, the two-address DS forms), plus TFE's status dword (`tfe`: MUBUF and MTBUF word 1
/// bit 23, MIMG word 0 bit 16 and LWE bit 17, FLAT has none).
fn mem_dwords(name: &str, enc: Enc, tfe: u16) -> u16 {
    let comps = if name.ends_with("xyzw") || name.ends_with("x4") || name.ends_with("b128") {
        4
    } else if name.ends_with("xyz") || name.ends_with("x3") || name.ends_with("b96") {
        3
    } else if name.ends_with("xy") || name.ends_with("x2") || name.ends_with("b64") || name.ends_with("u64") || name.ends_with("i64") || name.ends_with("f64") {
        2
    } else {
        1
    };
    // The DS forms that move two values (`ds_read2_b32`, `ds_read2st64_b64`, `ds_wrxchg2_rtn_b32`): twice the width.
    let two = enc == Enc::Ds && (name.contains("read2") || name.contains("wrxchg2"));
    comps * if two { 2 } else { 1 } + tfe
}

/// Whether `i` may write VGPR `v` (any lane). Conservative: the width of a destination counts at its upper bound (the VALU
/// forms: `valu_dwords`; the memory forms: `mem_dwords`), and an instruction that cannot be told apart counts as a write.
pub(self) fn writes_vgpr(i: &Inst, v: u16) -> bool {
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
            covers(i.vdst(), valu_dwords(name))
        }
        Enc::Vintrp => covers(i.vdst(), 1),
        // A DS instruction writes VDST when it reads or returns a value (the `_rtn` atomics, the reads, append and consume,
        // swizzle, permute, ordered count, the exchange forms); a write or an atomic without a return does not.
        Enc::Ds => {
            let returns = ["rtn", "read", "append", "consume", "swizzle", "permute", "ordered", "gws", "condxchg", "wrxchg"].iter().any(|k| name.contains(k));
            returns && covers(i.vdst(), mem_dwords(name, Enc::Ds, 0))
        }
        Enc::Mubuf | Enc::Mtbuf => {
            let tfe = (i.w1 >> 23 & 1) as u16;
            if name.contains("store") {
                false
            } else if name.contains("atomic") {
                i.glc() && covers(i.vdst(), mem_dwords(name, i.enc, tfe))
            } else {
                covers(i.vdst(), mem_dwords(name, i.enc, tfe))
            }
        }
        Enc::Mimg => {
            if name.starts_with("image_store") {
                return false;
            }
            let tfe = (i.w0 >> 16 & 3).count_ones() as u16;
            if name.starts_with("image_atomic") {
                return i.glc() && covers(i.vdst(), 2 + tfe);
            }
            // Components: the gathers return four, the others the DMASK's (the guide's image chapter); an upper bound.
            let comps = if name.starts_with("image_gather4") { 4 } else { (i.mimg_dmask().count_ones() as u16).max(1) };
            covers(i.vdst(), comps + tfe)
        }
        Enc::Flat | Enc::Global | Enc::Scratch => {
            if name.contains("store") {
                false
            } else if name.contains("atomic") {
                i.glc() && covers(i.vdst(), mem_dwords(name, i.enc, 0))
            } else {
                covers(i.vdst(), mem_dwords(name, i.enc, 0))
            }
        }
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
    /// Guide section 12.12: V_WRITELANE_B32 "Ignores exec mask" and writes the lane, V_READLANE_B32 reads it.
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

/// What `scan` found in a program.
#[derive(Debug, Default, Eq, PartialEq)]
pub(crate) struct Scan {
    /// The first cross-lane form not proven where it stands, as its key and reason (`@exec_not_full` where it holds under a
    /// full EXEC only and the scan cannot show one, `@m0_unknown`, `@m0_over_16_bits`, `@unaligned` and `@outside_lds` for an
    /// addtid form, `@slot_unproven` for a lane read of a spill slot, `@after_cmpx`, and the form's own reasons: `judge`).
    pub refused: Option<String>,
    /// Every such form in program order (the first is `refused`), for a survey.
    pub all: Vec<String>,
    /// The pcs of the `v_readfirstlane_b32` sites. Each is proven by how the translation reads it (`first_lane_unproven`),
    /// not by the scan.
    pub first_lane: Vec<u32>,
    /// Those of `first_lane` whose source VGPR is one value in every lane by construction (`uniform_src`): a read that took the
    /// own-lane path is exact there.
    pub first_lane_uniform: Vec<u32>,
}

/// Scans `insts` (a program of a group of `group_threads` threads with `lds_bytes` of LDS) for cross-lane forms and
/// checks each against the rules (`judge`) and the facts the scan knows where it stands.
pub(crate) fn scan(insts: &[Inst], wave64: bool, group_threads: u64, lds_bytes: u64) -> Scan {
    let g = Group { wave64, threads: group_threads, lds_bytes };
    let targets: HashSet<u32> = insts.iter().filter_map(|i| i.branch_target()).collect();
    let slots: HashSet<(u16, u32)> = insts.iter().filter_map(|i| i.const_lane_op()).filter(|&(w, _, _)| w).map(|(_, v, l)| (v, l)).collect();
    let flow = (!slots.is_empty()).then(|| Flow::new(insts));
    let mut full = g.whole_waves();
    let mut exec_eq: Option<u16> = None;
    let mut m0: Option<u32> = None;
    let mut prev_cmpx = false;
    let mut out = Scan::default();
    for (k, i) in insts.iter().enumerate() {
        if targets.contains(&i.pc) {
            full = false;
            exec_eq = None;
            m0 = None;
        }
        if let Some((key, verdict)) = judge(i, &g) {
            // A lane read of a lane some `v_writelane_b32` writes with a constant lane (a spilled SGPR) reads the translation's
            // slot for it, not the wave's lane: proven where the write is the lane's last (`Flow::slot_clean`).
            let slot = i.const_lane_op().filter(|&(w, v, l)| !w && slots.contains(&(v, l)));
            let mut bad: Option<String> = None;
            if prev_cmpx && key.starts_with("permlane") {
                bad = Some(format!("{key}@after_cmpx"));
            } else if let Some((_, v, l)) = slot {
                if !flow.as_ref().is_some_and(|f| f.slot_clean(k, v, l)) {
                    bad = Some(format!("readlane:imm{l}@slot_unproven"));
                }
            } else {
                match verdict {
                    Err(why) => bad = Some(why),
                    Ok(Need::Full) if !full => bad = Some(format!("{key}@exec_not_full")),
                    Ok(Need::Path) => out.first_lane.push(i.pc),
                    Ok(_) => {}
                }
            }
            // ds_{write,read}_addtid_b32 address M0[15:0] + {OFFSET1, OFFSET0} + TID * 4 (guide section 12.13): M0 a constant of
            // at most 16 bits (the translation adds all of M0), the address 4-aligned (the translation drops the low two bits),
            // and the existing lanes' words (up to one wave's) inside the program's LDS.
            if bad.is_none() && key.starts_with("addtid:") {
                bad = match m0 {
                    None => Some(format!("{key}@m0_unknown")),
                    Some(m) if m > 0xFFFF => Some(format!("{key}@m0_over_16_bits")),
                    Some(m) => {
                        let at = u64::from(m) + (u64::from(i.ds_offset1()) << 8 | u64::from(i.ds_offset0()));
                        if at % 4 != 0 {
                            Some(format!("{key}@unaligned"))
                        } else if at + 4 * g.threads.min(g.wave()) > lds_bytes {
                            Some(format!("{key}@outside_lds"))
                        } else {
                            None
                        }
                    }
                };
            }
            if let Some(why) = bad {
                out.refused.get_or_insert_with(|| why.clone());
                out.all.push(why);
            }
        }
        prev_cmpx = i.base_name().is_some_and(|n| n.starts_with("v_cmpx"));
        m0 = m0_after(i, m0);
        if sets_exec_full(i, exec_eq, wave64) {
            full = g.whole_waves();
            exec_eq = None;
        } else if writes_exec(i) {
            full = false;
            exec_eq = if wave64 { copies_exec_from(i) } else { None };
        } else if exec_eq.is_some_and(|x| may_write_sgpr_pair(i, x)) {
            exec_eq = None;
        }
    }
    if !out.first_lane.is_empty() {
        out.first_lane_uniform = uniform_src::uniform_sites(insts, &out.first_lane);
    }
    out
}

/// The first `v_readfirstlane_b32` of `sites` (`Scan::first_lane`) whose translation does not read the first active lane
/// of the whole wave exactly as the guide defines it (section 12.8: "Lane# = FindFirst1fromLSB(exec) (Lane# = 0 if exec is
/// zero)"), as its key. `report` is `rdna::translate::Output::first_lane`. Two paths are exact for every EXEC and every
/// group size (the translation, `T::wave_read_first`): the exchange path, which combines the two 32-lane halves of a wave64
/// through workgroup memory (lanes past the group's end do not count) and the one-subgroup path, where the wave is the
/// subgroup (a wave32) or the group is at most 32 threads (the other half of the wave has no work-item): the first set bit
/// of the subgroup's ballot of EXEC, lane 0 if none, read by a shuffle. A path that reads only a subgroup of a wave64, the
/// invocation's own value or an append's leader is not.
pub(crate) fn first_lane_unproven(sites: &[u32], uniform: &[u32], report: &[(u32, FirstLane)]) -> Option<String> {
    for &pc in sites {
        let mut seen = false;
        for (_, how) in report.iter().filter(|(at, _)| *at == pc) {
            seen = true;
            let name = match how {
                FirstLane::Exchange | FirstLane::OneSubgroup => continue,
                FirstLane::SubgroupWaves => "subgroup_waves",
                FirstLane::SubgroupOnly => "subgroup_only",
                FirstLane::Leader => "append_result",
                // The own-lane read gives the lane's own value where the wave's first active lane's is the guide's: the same when
                // the source holds one value in every lane (`uniform_src`).
                FirstLane::Own if uniform.contains(&pc) => continue,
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

    /// The scan's verdict: the first refusal, or None when every form is proven (a first-lane site is left to the translation).
    fn refused(words: &[u32], wave64: bool, threads: u64) -> Option<String> {
        scan(&decode(words), wave64, threads, 1 << 16).refused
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

    const SHR1: &str = "dpp16:0x111:bc0:fi0:bank f:row f@exec_not_full";

    #[test]
    fn the_games_reduction_is_proven_after_orn2_saveexec_and_not_after_a_partial_exec() {
        // s_orn2_saveexec_b64 is SOP1: vcc = exec; exec = exec | ~exec.
        let orn2 = asm::sop1("s_orn2_saveexec_b64", VCC, EXEC);
        assert_eq!(refused(&with(orn2, reduce()), true, 64), None);
        // The same block after `s_mov_b64 exec, vcc` (EXEC unknown): the first row_shr form is held back, and so is the permlane.
        let unknown = with(asm::sop1("s_mov_b64", EXEC, VCC), reduce());
        let found = scan(&decode(&unknown), true, 64, 0);
        assert_eq!(found.refused.as_deref(), Some(SHR1));
        assert_eq!(found.all.len(), 5, "{:?}", found.all);
        assert_eq!(found.all[4], "permlanex16:fi0@exec_not_full");
        // `s_mov_b64 exec, -1` is a full EXEC again.
        let again = with([asm::sop1("s_mov_b64", EXEC, VCC), asm::sop1("s_mov_b64", EXEC, NEG1)].concat(), reduce());
        assert_eq!(refused(&again, true, 64), None);
        // A v_cmpx in between clears it.
        let cmpx = with([asm::sop1("s_mov_b64", EXEC, NEG1), asm::vopc("v_cmpx_lg_u32", ZERO, v(6))].concat(), reduce());
        assert_eq!(refused(&cmpx, true, 64).as_deref(), Some(SHR1));
        // A group that is not a whole number of waves is never full, even after `s_mov_b64 exec, -1`.
        assert_eq!(refused(&with(asm::sop1("s_mov_b64", EXEC, NEG1), reduce()), true, 40).as_deref(), Some(SHR1));
    }

    #[test]
    fn a_branch_target_clears_the_full_exec() {
        // s_mov_b64 exec, -1; s_cbranch_execz +0 (the next instruction is its own target); the reduction.
        let p = with([asm::sop1("s_mov_b64", EXEC, NEG1), asm::sopp("s_cbranch_execz", 0)].concat(), reduce());
        assert_eq!(refused(&p, true, 64).as_deref(), Some(SHR1));
    }

    #[test]
    fn a_wrexec_write_clears_the_full_exec() {
        for name in ["s_andn1_wrexec_b64", "s_andn2_wrexec_b64"] {
            let p = with([asm::sop1("s_mov_b64", EXEC, NEG1), asm::sop1(name, VCC, VCC)].concat(), reduce());
            assert_eq!(refused(&p, true, 64).as_deref(), Some(SHR1), "{name}");
        }
    }

    /// `op d, dpp(s0), s1` with every register distinct; the aliasing never matters (the sources are read before the write).
    fn dpp(name: &str, ctrl: u32, bc: u32, fi: u32) -> Vec<u32> {
        asm::vop2_dpp(name, 3, 1, 5, ctrl, bc, fi, 0xF, 0xF)
    }

    #[test]
    fn dpp16_holds_for_every_op_register_aliasing_and_mask_where_the_guide_defines_it() {
        let partial = |body: Vec<u32>| with(asm::sop1("s_mov_b64", EXEC, VCC), body);
        let full = |body: Vec<u32>| with(asm::sop1("s_orn2_saveexec_b64", VCC, EXEC), body);
        // Any op, any aliasing, any bank and row mask: the same verdict under a full EXEC.
        for name in ["v_or_b32", "v_add_f32", "v_add_u32", "v_sub_f32", "v_min_f32", "v_mul_f32", "v_xor_b32", "v_and_b32"] {
            for (d, s0, s1) in [(3, 1, 5), (1, 1, 1), (3, 1, 1), (1, 1, 5), (5, 1, 5)] {
                let p = asm::vop2_dpp(name, d, s0, s1, 0x111, 0, 0, 0xF, 0xF);
                assert_eq!(refused(&full(p), true, 64), None, "{name} {d} {s0} {s1}");
            }
            assert_eq!(refused(&full(asm::vop2_dpp(name, 3, 1, 5, 0x111, 0, 0, 0x5, 0xA)), true, 64), None, "{name} masks");
        }
        // Every control of the guide's table 91, under a full EXEC, FI 0, BC 0.
        for ctrl in (0x000..=0x0FF).chain(0x101..=0x10F).chain(0x111..=0x11F).chain(0x121..=0x12F).chain([0x140, 0x141]).chain(0x150..=0x16F) {
            assert_eq!(refused(&full(dpp("v_or_b32", ctrl, 0, 0)), true, 64), None, "{ctrl:#x}");
        }
        // The controls the guide does not list.
        for ctrl in [0x100, 0x110, 0x120, 0x130, 0x142, 0x14F, 0x170, 0x1FF] {
            assert_eq!(refused(&full(dpp("v_or_b32", ctrl, 0, 0)), true, 64), Some(format!("dpp16:{ctrl:#x}:bc0:fi0:bank f:row f@ctrl_not_in_guide")), "{ctrl:#x}");
        }
        // FI 0 and BC 0: a full EXEC only. BC 1 (the source always inside the row) and FI 1: every EXEC.
        assert_eq!(refused(&partial(dpp("v_or_b32", 0x111, 0, 0)), true, 64).as_deref(), Some(SHR1));
        assert_eq!(refused(&partial(dpp("v_or_b32", 0xb1, 1, 0)), true, 64), None);
        assert_eq!(refused(&partial(dpp("v_or_b32", 0x128, 1, 0)), true, 64), None);
        assert_eq!(refused(&partial(dpp("v_or_b32", 0x111, 0, 1)), true, 64), None);
        assert_eq!(refused(&partial(dpp("v_or_b32", 0xb1, 1, 1)), true, 64), None);
        assert_eq!(refused(&partial(dpp("v_or_b32", 0xb1, 0, 1)), true, 64), None);
        // BC 1 on a shift: an out-of-row source reads 0 (LLVM `bound_ctrl`) under every EXEC, every shift amount, both FI values.
        for ctrl in (0x101..=0x10F).chain(0x111..=0x11F) {
            for fi in [0, 1] {
                assert_eq!(refused(&partial(dpp("v_or_b32", ctrl, 1, fi)), true, 64), None, "{ctrl:#x} fi{fi}");
                assert_eq!(refused(&full(dpp("v_or_b32", ctrl, 1, fi)), true, 64), None, "{ctrl:#x} fi{fi} full");
                // The census counts the form where it can fall outside the row, whatever the EXEC.
                assert_eq!(rule_sites(&decode(&partial(dpp("v_or_b32", ctrl, 1, fi)))), (1, 0), "{ctrl:#x} fi{fi} census");
            }
            // BC 0 keeps its rule (a full EXEC) and is not counted.
            assert_eq!(rule_sites(&decode(&full(dpp("v_or_b32", ctrl, 0, 0)))), (0, 0), "{ctrl:#x} bc0 census");
        }
        // BC 1 with a control that stays inside the row changes nothing: every EXEC as before, and not counted.
        for ctrl in [0x000, 0xb1, 0x121, 0x12F, 0x140, 0x141, 0x150, 0x16F] {
            assert_eq!(refused(&partial(dpp("v_or_b32", ctrl, 1, 0)), true, 64), None, "{ctrl:#x}");
            assert_eq!(rule_sites(&decode(&partial(dpp("v_or_b32", ctrl, 1, 0)))), (0, 0), "{ctrl:#x} census");
        }
        // A reserved control stays a guard with BC 1 as with BC 0; a carry form under a shift stays refused; FI 1 still needs whole rows.
        for ctrl in [0x100, 0x110, 0x120, 0x130, 0x13F, 0x142, 0x14F, 0x170, 0x1FF] {
            assert_eq!(refused(&full(dpp("v_or_b32", ctrl, 1, 0)), true, 64), Some(format!("dpp16:{ctrl:#x}:bc1:fi0:bank f:row f@ctrl_not_in_guide")), "{ctrl:#x}");
        }
        let addc_shr = with(asm::sop1("s_mov_b64", EXEC, VCC), asm::vop2_dpp("v_addc_co_u32", 1, 1, 5, 0x111, 1, 0, 0xF, 0xF));
        assert_eq!(refused(&addc_shr, true, 64).as_deref(), Some("dpp16:0x111:bc1:fi0:bank f:row f@carry_under_dpp"));
        assert_eq!(refused(&partial(dpp("v_or_b32", 0x111, 1, 1)), true, 40).as_deref(), Some("dpp16:0x111:bc1:fi1:bank f:row f@partial_row"));
        // FI 1 reads an off lane's VGPR: its row must exist.
        assert_eq!(refused(&partial(dpp("v_or_b32", 0x111, 0, 1)), true, 40).as_deref(), Some("dpp16:0x111:bc0:fi1:bank f:row f@partial_row"));
        assert_eq!(refused(&partial(dpp("v_or_b32", 0x111, 0, 1)), true, 48), None);
        // A compare writes a mask, a modifier is not defined, a carry form needs its source inside the row and every lane's write.
        let cmp = with(vec![], vec![vec![0x7C00_0000 | asm::op(rdna::Enc::Vopc, "v_cmp_lt_f32") << 17 | 5 << 9 | 250, 1 | 0xb1 << 8 | 1 << 19 | 0xF << 24 | 0xF << 28]].concat());
        assert_eq!(refused(&cmp, true, 64).as_deref(), Some("dpp16:0xb1:bc1:fi0:bank f:row f@encoding"));
        let neg = with(vec![], vec![0x0000_0000 | asm::op(rdna::Enc::Vop2, "v_or_b32") << 25 | 3 << 17 | 5 << 9 | 250, 1 | 0x111 << 8 | 1 << 20 | 0xF << 24 | 0xF << 28].to_vec());
        assert_eq!(refused(&neg, true, 64).as_deref(), Some("dpp16:0x111:bc0:fi0:bank f:row f@modifiers"));
        let addc = |ctrl: u32, bank: u32| with(asm::sop1("s_mov_b64", EXEC, VCC), asm::vop2_dpp("v_addc_co_u32", 1, 1, 5, ctrl, 1, 0, bank, 0xF));
        assert_eq!(refused(&addc(0xb1, 0xF), true, 64), None);
        assert_eq!(refused(&addc(0xb1, 0x3), true, 64).as_deref(), Some("dpp16:0xb1:bc1:fi0:bank 3:row f@carry_under_dpp"));
        // v_mov_b32 and the VOP1 form.
        assert_eq!(refused(&partial(asm::vop1_dpp("v_mov_b32", 3, 1, 0xb1, 1, 0, 0xF, 0xF)), true, 64), None);
        // A wave32 program: the same rules (a wave32's EXEC starts full when the group is whole waves).
        assert_eq!(refused(&with(vec![], dpp("v_or_b32", 0x111, 0, 0)), false, 64), None);
        assert_eq!(refused(&with(vec![], dpp("v_or_b32", 0x111, 0, 0)), false, 48).as_deref(), Some(SHR1));
        assert_eq!(refused(&with(asm::sop1("s_mov_b32", EXEC, NEG1), dpp("v_or_b32", 0x111, 0, 0)), false, 64), None);
        assert_eq!(refused(&with(asm::sop1("s_mov_b32", EXEC, NEG1), dpp("v_or_b32", 0x111, 0, 0)), true, 64).as_deref(), Some(SHR1));
    }

    #[test]
    fn dpp8_holds_with_fetch_inactive_under_every_exec_and_without_under_a_full_one() {
        let partial = |body: Vec<u32>| with(asm::sop1("s_mov_b64", EXEC, VCC), body);
        let d8 = |code: u32, sel: u32| vec![0x0000_0000 | asm::op(rdna::Enc::Vop2, "v_or_b32") << 25 | 3 << 17 | 5 << 9 | code, 1 | sel << 8];
        for sel in [0x0, 0xFFFFFF, 0x688B01, 0x123456] {
            assert_eq!(refused(&partial(d8(234, sel)), true, 64), None, "{sel:#x}");
            assert_eq!(refused(&partial(d8(233, sel)), true, 64).as_deref(), Some("dpp8:fi0@exec_not_full"), "{sel:#x}");
            assert_eq!(refused(&with(vec![], d8(233, sel)), true, 64), None, "{sel:#x}");
        }
        assert_eq!(refused(&partial(d8(234, 1)), true, 36).as_deref(), Some("dpp8:fi1@partial_group"));
    }

    #[test]
    fn a_lane_read_takes_any_constant_lane_under_every_exec() {
        let partial = |body: Vec<u32>| with(asm::sop1("s_mov_b64", EXEC, VCC), body);
        let lane = |n: u32| asm::vop3("v_readlane_b32_e64", 28, v(1), k(n), 0, 0);
        for n in 0..=64 {
            assert_eq!(refused(&partial(lane(n)), true, 64), None, "{n}");
        }
        // The inline constants -1 (lane 63), -16 (lane 48) and a literal.
        assert_eq!(refused(&partial(asm::vop3("v_readlane_b32_e64", 28, v(1), NEG1, 0, 0)), true, 64), None);
        assert_eq!(refused(&partial(asm::vop3("v_readlane_b32_e64", 28, v(1), 208, 0, 0)), true, 64), None);
        // A lane the group's last wave has no work-item in; a lane of a whole wave; wave32 takes the lane mod 32.
        assert_eq!(refused(&partial(lane(30)), true, 24), Some("readlane:imm30@lane_absent".to_string()));
        assert_eq!(refused(&partial(lane(23)), true, 24), None);
        assert_eq!(refused(&partial(lane(30)), true, 88), Some("readlane:imm30@lane_absent".to_string()));
        assert_eq!(refused(&partial(lane(63)), true, 128), None);
        assert_eq!(refused(&partial(lane(40)), false, 32), None);
        assert_eq!(refused(&partial(lane(40)), false, 40).as_deref(), Some("readlane:imm8@lane_absent"));
        assert_eq!(refused(&partial(lane(39)), false, 40), None);
        // An SGPR lane select, a VGPR source that is not a VGPR.
        assert_eq!(refused(&partial(asm::vop3("v_readlane_b32_e64", 28, v(1), 4, 0, 0)), true, 64), None);
        // (A group that is not a whole number of waves: the lane it names may have no work-item, the translation reads 0.)
        for threads in [8, 40, 48, 96, 100] {
            assert_eq!(refused(&partial(asm::vop3("v_readlane_b32_e64", 28, v(1), 4, 0, 0)), true, threads), None, "{threads}");
        }
        assert_eq!(refused(&partial(asm::vop3("v_readlane_b32_e64", 28, v(1), 126, 0, 0)), true, 64).as_deref(), Some("readlane@lane_not_scalar"));
        assert_eq!(refused(&partial(asm::vop3("v_readlane_b32_e64", 28, 7, k(3), 0, 0)), true, 64).as_deref(), Some("readlane:imm3@source_not_vgpr"));
    }

    #[test]
    fn the_permlanes_take_any_constant_selects_with_fetch_inactive_under_every_exec() {
        let partial = |body: Vec<u32>| with(asm::sop1("s_mov_b64", EXEC, VCC), body);
        let x16 = |s1: u32, s2: u32, opsel: u32| asm::vop3("v_permlanex16_b32", 0, v(1), s1, s2, opsel);
        let p16 = |s1: u32, s2: u32, opsel: u32| asm::vop3("v_permlane16_b32", 0, v(1), s1, s2, opsel);
        assert_eq!(refused(&partial(x16(NEG1, NEG1, 1)), true, 64), None);
        assert_eq!(refused(&partial(p16(k(5), 193, 3)), true, 64), None);
        assert_eq!(refused(&partial(x16(NEG1, NEG1, 2)), true, 64).as_deref(), Some("permlanex16:fi0@exec_not_full"));
        assert_eq!(refused(&partial(p16(k(5), 193, 0)), true, 64).as_deref(), Some("permlane16:fi0@exec_not_full"));
        assert_eq!(refused(&with(asm::sop1("s_mov_b64", EXEC, NEG1), x16(NEG1, NEG1, 2)), true, 64), None);
        // An SGPR select is a scalar value, EXEC is not; a reserved op_sel bit, a group whose rows are not whole.
        assert_eq!(refused(&partial(x16(4, 6, 1)), true, 64), None);
        assert_eq!(refused(&partial(x16(4, 126, 1)), true, 64).as_deref(), Some("permlanex16:fi1@lanesel_not_scalar"));
        assert_eq!(refused(&partial(x16(NEG1, NEG1, 5)), true, 64).as_deref(), Some("permlanex16:fi1@opsel_reserved"));
        assert_eq!(refused(&partial(x16(NEG1, NEG1, 1)), true, 48).as_deref(), Some("permlanex16:fi1@partial_row"));
        assert_eq!(refused(&partial(p16(NEG1, NEG1, 1)), true, 48), None);
        // Not directly after a v_cmpx (guide 6.10); another instruction between is allowed.
        let after = with([asm::sop1("s_mov_b64", EXEC, NEG1), asm::vopc("v_cmpx_lg_u32", ZERO, v(6))].concat(), x16(NEG1, NEG1, 1));
        assert_eq!(refused(&after, true, 64).as_deref(), Some("permlanex16:fi1@after_cmpx"));
        let between = with([asm::vopc("v_cmpx_lg_u32", ZERO, v(6)), asm::vop1("v_mov_b32", 0, v(0))].concat(), x16(NEG1, NEG1, 1));
        assert_eq!(refused(&between, true, 64), None);
    }

    #[test]
    fn the_lds_lane_forms_by_address_follow_the_guide() {
        let one = |name: &str, off: u32, threads: u64| refused(&with(vec![], asm::ds(name, 0, 0, 1, off & 0xFF, off >> 8)), true, threads);
        // Every swizzle mode the guide defines: and/or/xor, quad, FFT, rotate without a mask.
        for off in [0x041F, 0x401F, 0x8000 | 0x1B, 0xE000 | 0x10, 0xC000 | 5 << 5, 0xC000 | 0x400 | 3 << 5] {
            assert_eq!(one("ds_swizzle_b32", off, 64), None, "{off:#x}");
        }
        // Rotate with a mask takes the pseudocode, for every mask, both directions, every rotation; counted by the census.
        for mask in 0..32u32 {
            for rot in [0u32, 1, 5, 16, 31] {
                for dir in [0u32, 0x400] {
                    let off = 0xC000 | dir | rot << 5 | mask;
                    assert_eq!(one("ds_swizzle_b32", off, 64), None, "{off:#x}");
                    assert_eq!(one("ds_swizzle_b32", off, 32), None, "{off:#x}");
                    let sites = rule_sites(&decode(&with(vec![], asm::ds("ds_swizzle_b32", 0, 0, 1, off & 0xFF, off >> 8))));
                    assert_eq!(sites, (0, u32::from(mask != 0)), "{off:#x}");
                }
            }
        }
        // Other modes are not counted (FFT, quad, and/or/xor). The masked rotation works in a padded group too.
        for off in [0xE000 | 1, 0xE000 | 0x10, 0x8000 | 0x1B, 0x041F, 0xBFFF] {
            assert_eq!(rule_sites(&decode(&with(vec![], asm::ds("ds_swizzle_b32", 0, 0, 1, off & 0xFF, off >> 8)))), (0, 0), "{off:#x}");
        }
        assert_eq!(one("ds_swizzle_b32", 0xC000 | 1 << 5 | 1, 48), None);
        // The permutes take any index (a VGPR), offset0 any, offset1 zero.
        assert_eq!(one("ds_bpermute_b32", 0x40, 64), None);
        assert_eq!(one("ds_permute_b32", 0, 32), None);
        assert_eq!(one("ds_permute_b32", 0x100, 64).as_deref(), Some("ds_permute_b32@offset1_not_defined"));
        // A group that is not a whole number of 32-lane subgroups runs padded to whole ones: the same forms hold in it.
        for threads in [1, 8, 20, 48, 100] {
            assert_eq!(one("ds_bpermute_b32", 0, threads), None, "{threads}");
            assert_eq!(one("ds_permute_b32", 0, threads), None, "{threads}");
            assert_eq!(one("ds_swizzle_b32", 0x041F, threads), None, "{threads}");
            assert_eq!(one("ds_bpermute_b32", 0x100, threads).as_deref(), Some("ds_bpermute_b32@offset1_not_defined"), "{threads}");
        }
        // No cross-lane form: nothing to refuse.
        assert_eq!(refused(&with(vec![], asm::vop2("v_or_b32", 1, v(1), 1)), true, 8), None);
    }

    /// The game's second reduction of cs 0x1008a08e00 (pc 0xe7c to 0xeb8): `s_mov_b64 exec, s42`, zeroing moves, `s_orn2_saveexec_b64
    /// vcc, s42`, the reduction. Between the moves and the orn2 the program may do `extra`.
    fn s42_block(extra: Vec<u32>) -> Vec<u32> {
        let head = [asm::sop1("s_mov_b64", EXEC, 42), asm::vop1("v_mov_b32", 28, ZERO), asm::vop1("v_mov_b32", 20, ZERO), extra, asm::sop1("s_orn2_saveexec_b64", VCC, 42)].concat();
        with(head, reduce())
    }

    #[test]
    fn orn2_saveexec_of_the_pair_exec_was_copied_from_is_a_full_exec() {
        // Group of 8 threads: nothing is full at the start, so only the rule can make the reduction proven.
        assert_eq!(refused(&s42_block(vec![]), true, 64), None);
        // The ISA gives X | ~X for EXEC == X; with the orn2 reading another pair it does not hold.
        let other = with([asm::sop1("s_mov_b64", EXEC, 42), asm::sop1("s_orn2_saveexec_b64", VCC, 44)].concat(), reduce());
        assert_eq!(refused(&other, true, 64).as_deref(), Some(SHR1));
        // A write to s42 or s43 after the copy drops the fact (SALU, lane read, compare, scalar load); s44 does not.
        for extra in [asm::sop1("s_mov_b32", 42, ZERO), asm::sop1("s_mov_b32", 43, ZERO), asm::sop1("s_mov_b64", 42, ZERO), asm::sop1("s_mov_b64", 41, ZERO),
            asm::vop3("v_readlane_b32_e64", 43, v(1), k(31), 0, 0), asm::vop3("v_cmp_lt_f32", 42, v(1), v(2), 0, 0)] {
            assert_eq!(refused(&s42_block(extra.clone()), true, 64).as_deref(), Some(SHR1), "{extra:x?}");
        }
        for extra in [asm::sop1("s_mov_b32", 44, ZERO), asm::vop3("v_readlane_b32_e64", 40, v(1), k(31), 0, 0)] {
            assert_eq!(refused(&s42_block(extra.clone()), true, 64), None, "{extra:x?}");
        }
        // A second EXEC write between (another copy) and a branch target between drop it too.
        let again = with([asm::sop1("s_mov_b64", EXEC, 42), asm::sop1("s_mov_b64", EXEC, 10), asm::sop1("s_orn2_saveexec_b64", VCC, 42)].concat(), reduce());
        assert_eq!(refused(&again, true, 64).as_deref(), Some(SHR1));
        let branch = with([asm::sop1("s_mov_b64", EXEC, 42), asm::sopp("s_cbranch_execz", 0), asm::sop1("s_orn2_saveexec_b64", VCC, 42)].concat(), reduce());
        assert_eq!(refused(&branch, true, 64).as_deref(), Some(SHR1));
    }

    #[test]
    fn the_vcc_form_of_the_image_table_program_counts_as_full_and_a_vcc_write_between_does_not() {
        // s_mov_b64 exec, vcc; v_readlane s2, s3; s_orn2_saveexec_b64 vcc, vcc; the reduction.
        let block = |extra: Vec<u32>| {
            let head = [asm::sop1("s_mov_b64", EXEC, VCC), asm::vop3("v_readlane_b32_e64", 2, v(1), k(31), 0, 0), asm::vop3("v_readlane_b32_e64", 3, v(1), k(63), 0, 0), extra,
                asm::sop1("s_orn2_saveexec_b64", VCC, VCC)].concat();
            with(head, reduce())
        };
        assert_eq!(refused(&block(vec![]), true, 64), None);
        // A VOPC (writes VCC) or a VOP3 compare into VCC between: unknown again.
        for extra in [asm::vopc("v_cmp_lt_f32", ZERO, v(6)), asm::vop3("v_cmp_lt_f32", 106, v(1), v(2), 0, 0)] {
            assert_eq!(refused(&block(extra.clone()), true, 64).as_deref(), Some(SHR1), "{extra:x?}");
        }
    }

    #[test]
    fn an_sdwa_compare_into_another_pair_keeps_the_exec_pair_fact() {
        // The game's reduction (cs with `s_mov_b64 exec, vcc`, an SDWA compare into s[42:43], readlanes, `s_orn2_saveexec_b64 vcc, vcc`): the
        // compare's SDST (SD = 1) is s42, so VCC still equals EXEC; with SD = 0 it writes VCC itself and the fact is dropped.
        let sdwa_cmp = |sd: bool, sdst: u32| {
            let mut w = asm::vopc("v_cmp_lt_f32", 249, v(6));
            // SDWAB: SRC0 [7:0], SDST [14:8], SD [15], SRC0_SEL [18:16] (6 = dword), SRC1_SEL [26:24] (6 = dword).
            w.push(1 | sdst << 8 | u32::from(sd) << 15 | 6 << 16 | 6 << 24);
            w
        };
        let block = |extra: Vec<u32>| {
            let head = [asm::sop1("s_mov_b64", EXEC, VCC), extra, asm::sop1("s_orn2_saveexec_b64", VCC, VCC)].concat();
            with(head, reduce())
        };
        assert_eq!(refused(&block(sdwa_cmp(true, 42)), true, 64), None);
        assert_eq!(refused(&block(sdwa_cmp(true, 106)), true, 64).as_deref(), Some(SHR1));
        assert_eq!(refused(&block(sdwa_cmp(false, 42)), true, 64).as_deref(), Some(SHR1));
    }

    #[test]
    fn an_addtid_form_takes_any_offset_and_any_known_m0_inside_the_lds() {
        let addtid = |head: Vec<u32>, off0: u32, off1: u32| with(head, asm::ds("ds_write_addtid_b32", 0, 1, 0, off0, off1));
        let m0_is = |value: u32| asm::sopk("s_movk_i32", M0, value);
        let key = "addtid:ds_write_addtid_b32:off0=0:off1=6";
        // offset1 6 is 1536 bytes: 64 lanes' words end at M0 + 1536 + 256.
        assert_eq!(scan(&decode(&addtid(m0_is(0), 0, 6)), true, 64, 1792).refused, None);
        assert_eq!(scan(&decode(&addtid(m0_is(0), 0, 6)), true, 64, 1791).refused, Some(format!("{key}@outside_lds")));
        // Every M0 the sixteen bits hold and the LDS has room for, and every offset.
        for m0 in [0, 4, 128, 256, 1000, 4096, 0x7FFC] {
            assert_eq!(scan(&decode(&addtid(m0_is(m0), 0, 0)), true, 64, 0x8000 + 256).refused, None, "{m0}");
        }
        for off1 in 0..=20 {
            assert_eq!(scan(&decode(&addtid(m0_is(128), 4, off1)), true, 64, 128 + 4 + (20 << 8) + 256).refused, None, "{off1}");
        }
        // M0 over sixteen bits (a negative movk is one), an unaligned address, a group of 8 threads (8 words).
        assert_eq!(scan(&decode(&addtid(m0_is(0x8000), 0, 0)), true, 64, 1 << 20).refused.as_deref(), Some("addtid:ds_write_addtid_b32:off0=0:off1=0@m0_over_16_bits"));
        assert_eq!(scan(&decode(&addtid(asm::sop1("s_mov_b32", M0, 0x30000 >> 0), 0, 0)), true, 64, 1 << 20).refused.is_some(), true);
        assert_eq!(scan(&decode(&addtid(m0_is(2), 0, 0)), true, 64, 1 << 20).refused.as_deref(), Some("addtid:ds_write_addtid_b32:off0=0:off1=0@unaligned"));
        assert_eq!(scan(&decode(&addtid(m0_is(0), 1, 0)), true, 64, 1 << 20).refused.as_deref(), Some("addtid:ds_write_addtid_b32:off0=1:off1=0@unaligned"));
        assert_eq!(scan(&decode(&addtid(m0_is(0), 0, 0)), true, 8, 32).refused, None);
        assert_eq!(scan(&decode(&addtid(m0_is(0), 0, 0)), true, 8, 31).refused.as_deref(), Some("addtid:ds_write_addtid_b32:off0=0:off1=0@outside_lds"));
        // M0 never set, set from an SGPR, set then overwritten by a lane read, or set before a branch target: unknown.
        let key0 = "addtid:ds_write_addtid_b32:off0=0:off1=0@m0_unknown";
        assert_eq!(scan(&decode(&addtid(vec![], 0, 0)), true, 64, 2048).refused.as_deref(), Some(key0));
        assert_eq!(scan(&decode(&addtid(asm::sop1("s_mov_b32", M0, 5), 0, 0)), true, 64, 2048).refused.as_deref(), Some(key0));
        let lane_read = [m0_is(0), asm::vop3("v_readlane_b32_e64", 124, v(1), k(31), 0, 0)].concat();
        assert_eq!(scan(&decode(&addtid(lane_read, 0, 0)), true, 64, 2048).refused.as_deref(), Some(key0));
        let target = [m0_is(0), asm::sopp("s_cbranch_execz", 0)].concat();
        assert_eq!(scan(&decode(&addtid(target, 0, 0)), true, 64, 2048).refused.as_deref(), Some(key0));
        // A write to another SGPR leaves it; s_mov_b32 m0 from an inline constant sets it.
        assert_eq!(scan(&decode(&addtid([m0_is(0), asm::sop1("s_mov_b32", 5, 7)].concat(), 0, 0)), true, 64, 2048).refused, None);
        assert_eq!(scan(&decode(&addtid(asm::sop1("s_mov_b32", M0, k(0)), 0, 0)), true, 64, 2048).refused, None);
    }

    #[test]
    fn a_lane_read_of_a_spilled_lane_is_proven_only_where_its_write_is_the_last_to_the_vgpr() {
        let write = |vgpr: u32, lane: u32| asm::vop3("v_writelane_b32_e64", vgpr, 0, k(lane), 0, 0);
        let read = |vgpr: u32, lane: u32| asm::vop3("v_readlane_b32_e64", 1, v(vgpr), k(lane), 0, 0);
        // No write to the lane in the program: the translation reads the wave's lane (any constant lane).
        for lane in 0..64 {
            assert_eq!(scan(&decode(&with(vec![], read(26, lane))), true, 64, 0), Scan::default(), "{lane}");
        }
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
    fn a_first_lane_read_is_proven_by_the_path_the_translation_took_for_every_exec_and_group_size() {
        let after = with(asm::sop1("s_mov_b64", EXEC, VCC), asm::vop1("v_readfirstlane_b32", 7, v(3)));
        let at = decode(&after).iter().find(|i| i.base_name() == Some("v_readfirstlane_b32")).unwrap().pc;
        for (wave64, threads) in [(true, 64), (true, 128), (true, 40), (true, 8), (false, 64), (false, 40), (false, 8)] {
            let found = scan(&decode(&after), wave64, threads, 0);
            assert_eq!(found, Scan { refused: None, all: vec![], first_lane: vec![at], first_lane_uniform: vec![] }, "{wave64} {threads}");
        }
        let found = scan(&decode(&after), true, 64, 0);
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at, FirstLane::Exchange)]), None);
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at, FirstLane::OneSubgroup)]), None);
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at, FirstLane::Exchange), (at, FirstLane::Exchange)]), None);
        for (how, name) in [(FirstLane::SubgroupWaves, "subgroup_waves"), (FirstLane::SubgroupOnly, "subgroup_only"), (FirstLane::Leader, "append_result"), (FirstLane::Own, "own_lane")] {
            assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at, how)]), Some(format!("readfirstlane@{name}")));
        }
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at, FirstLane::Exchange), (at, FirstLane::Own)]).as_deref(), Some("readfirstlane@own_lane"));
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[]).as_deref(), Some("readfirstlane@path_unreported"));
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at + 4, FirstLane::Exchange)]).as_deref(), Some("readfirstlane@path_unreported"));
        // Under a known full EXEC it is still decided by the path: an own-lane read in divergent code is not the first lane's.
        let full = with(vec![], asm::vop1("v_readfirstlane_b32", 7, v(3)));
        assert_eq!(scan(&decode(&full), true, 64, 0).first_lane.len(), 1);
        // A source that is not a VGPR.
        assert_eq!(refused(&with(vec![], asm::vop1("v_readfirstlane_b32", 7, M0)), true, 64).as_deref(), Some("readfirstlane@source_not_vgpr"));
    }

    /// The source of a first-lane read: one value in every lane where it is built in the block from uniform inputs.
    #[test]
    fn a_first_lane_source_built_in_the_block_from_uniform_inputs_is_one_value_in_every_lane() {
        let guard = || asm::sop1("s_mov_b64", EXEC, VCC);
        let read = |body: Vec<u32>| {
            let p = with(guard(), [body, asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
            let found = scan(&decode(&p), true, 64, 0);
            assert_eq!(found.first_lane.len(), 1);
            found.first_lane_uniform.len() == 1
        };
        // A constant, an SGPR (never written: one value for the wave), and operations of them.
        assert!(read(asm::vop1("v_mov_b32", 3, k(5))));
        assert!(read(asm::vop1("v_mov_b32", 3, 8)));
        assert!(read([asm::vop1("v_mov_b32", 4, 8), asm::vop2("v_add_u32", 3, k(2), v(4))].concat()));
        // The lane id and anything built from it, a register defined before the block, an op that keeps the old value of lanes
        // that are off or reads a mask: not.
        assert!(!read(asm::vop1("v_mov_b32", 3, v(0))));
        assert!(!read(vec![]));
        assert!(!read([asm::vop1("v_mov_b32", 4, v(0)), asm::vop2("v_add_u32", 3, k(2), v(4))].concat()));
        assert!(!read([asm::vop1("v_mov_b32", 3, k(5)), asm::vop2("v_cndmask_b32", 3, k(1), v(3))].concat()));
        // An SGPR that a compare wrote is a lane mask, not one value; an EXEC write between clears the proof.
        assert!(!read([asm::vopc("v_cmp_lt_u32", ZERO, v(0)), asm::vop1("v_mov_b32", 3, VCC)].concat()));
        assert!(!read([asm::vop1("v_mov_b32", 3, k(5)), asm::sop1("s_mov_b64", EXEC, VCC)].concat()));
        // A branch target keeps what was built before it when no EXEC write can have run on a path in (the branch leaves EXEC
        // as it is, so the lanes that read are among the lanes that wrote), and loses it when one can have.
        let p = with(vec![], [asm::vop1("v_mov_b32", 3, k(5)), asm::sopp("s_cbranch_execz", 0), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert_eq!(scan(&decode(&p), true, 64, 0).first_lane_uniform.len(), 1);
        let p = with(vec![], [asm::vop1("v_mov_b32", 3, k(5)), asm::sop1("s_mov_b64", EXEC, VCC), asm::sopp("s_cbranch_execz", 0), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert!(scan(&decode(&p), true, 64, 0).first_lane_uniform.is_empty());
        // A v_cmpx only narrows EXEC: the lanes left ran the write. A move into EXEC may turn lanes on: not.
        let p = with(vec![], [asm::vop1("v_mov_b32", 3, k(5)), asm::vopc("v_cmpx_lt_u32", ZERO, v(0)), asm::sopp("s_cbranch_execz", 0), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert_eq!(scan(&decode(&p), true, 64, 0).first_lane_uniform.len(), 1);
        let p = with(vec![], [asm::vopc("v_cmpx_lt_u32", ZERO, v(0)), asm::vop1("v_mov_b32", 3, k(5)), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert_eq!(scan(&decode(&p), true, 64, 0).first_lane_uniform.len(), 1);
        let p = with(vec![], [asm::vopc("v_cmpx_lt_u32", ZERO, v(0)), asm::vop1("v_mov_b32", 3, k(5)), asm::sop1("s_mov_b64", EXEC, VCC), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert!(scan(&decode(&p), true, 64, 0).first_lane_uniform.is_empty());
        // A v_cmpx writes EXEC and no SGPR pair (RDNA2 ISA 6.2.2): an SGPR (here VCC) that was one value stays one. A v_cmp writes VCC.
        let p = with(vec![], [asm::vopc("v_cmpx_lt_u32", ZERO, v(0)), asm::vop1("v_mov_b32", 3, VCC), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert_eq!(scan(&decode(&p), true, 64, 0).first_lane_uniform.len(), 1);
        let p = with(vec![], [asm::vopc("v_cmp_lt_u32", ZERO, v(0)), asm::vop1("v_mov_b32", 3, VCC), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert!(scan(&decode(&p), true, 64, 0).first_lane_uniform.is_empty());
        // A compare of uniform values is one mask: a v_cndmask by it is one value.
        let p = with(vec![], [asm::vopc("v_cmp_lt_u32", k(3), v(5)), asm::vop1("v_mov_b32", 5, k(9)), asm::vopc("v_cmp_lt_u32", k(3), v(5)), asm::vop2("v_cndmask_b32", 3, k(1), v(5)), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        assert_eq!(scan(&decode(&p), true, 64, 0).first_lane_uniform.len(), 1);
        // The own-lane path is accepted only where the source is proven.
        let p = with(guard(), [asm::vop1("v_mov_b32", 3, k(5)), asm::vop1("v_readfirstlane_b32", 7, v(3))].concat());
        let found = scan(&decode(&p), true, 64, 0);
        let at = found.first_lane[0];
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at, FirstLane::Own)]), None);
        assert_eq!(first_lane_unproven(&found.first_lane, &found.first_lane_uniform, &[(at, FirstLane::SubgroupOnly)]).as_deref(), Some("readfirstlane@subgroup_only"));
    }

    /// A survey of captured shapes (`SCAN_DIRS`, store input folders joined by `;`): every cross-lane refusal of each shape.
    #[test]
    #[ignore]
    fn survey() {
        let dirs = std::env::var("SCAN_DIRS").unwrap();
        for d in dirs.split(';') {
            for sh in super::super::compute::read_shapes(std::path::Path::new(d)).unwrap() {
                let regs = super::super::compute::ComputeRegs::read(&sh.capture.header).unwrap();
                let threads = u64::from(regs.num_thread[0]) * u64::from(regs.num_thread[1]) * u64::from(regs.num_thread[2]);
                let insts = rdna::decode_program(&sh.capture.code).unwrap();
                let r = scan(&insts, sh.wave64, threads, u64::from(regs.lds_dwords()) * 4);
                let masks = rdna::wavemask::reads_mask_values(&insts, sh.wave64);
                println!("SURVEY {:016x} wave64 {} thr {} lds {} masks {} first_lane {} refused {:?}", sh.capture.code_hash, sh.wave64, threads, regs.lds_dwords(), masks, r.first_lane.len(), r.all);
                // The whole lowering's verdict, not the scan's alone (the translation's first-lane paths, warnings, bindings).
                if let Err(refusal) = sh.lower() {
                    println!("LOWER {:016x} wave64 {} {} [{}]", sh.capture.code_hash, sh.wave64, refusal.name, refusal.detail);
                }
                // SCAN_DUMP=<code hashes>: the listing of those programs.
                if std::env::var("SCAN_DUMP").is_ok_and(|h| h.contains(&format!("{:016x}", sh.capture.code_hash))) {
                    println!("DUMPSITES {:016x} sites {:x?} uniform {:x?}", sh.capture.code_hash, r.first_lane, r.first_lane_uniform);
                    for i in &insts {
                        println!("DUMP {:016x} {:#06x}: {}", sh.capture.code_hash, i.pc, rdna::disasm(i));
                    }
                }
            }
        }
    }
}
