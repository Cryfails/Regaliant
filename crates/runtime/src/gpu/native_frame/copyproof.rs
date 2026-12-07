//! A proof, once per program, that a dispatch copies dwords from one buffer to another by a rule the CPU can evaluate, and what
//! one dispatch of such a program copies.
//!
//! A game that builds descriptors on the GPU (a table of T# and S# copied from a staging table the CPU wrote) runs a compute
//! program that stores into the table. The CPU never decoded those words, so no view or sampler was registered for them. When the
//! stored words are proven to be the words of memory the CPU holds, the CPU knows them (`Guest`'s forward source), and the
//! descriptor takes the path of any descriptor the CPU holds. Nothing here runs a program: the proof is a dataflow over the
//! decoded instructions (no program is named by its address, hash or instruction list), and a program without a rule for every
//! instruction has no proof and its writes stay what they were (`desc_gpu_written_*`).
//!
//! What the dataflow proves: a program whose only memory effects are one typed buffer load and one typed buffer store of the same
//! components, through two descriptors held in unmodified user SGPRs, at the element index `i = (workgroup id X << shift) + thread id X`
//! for the store and either `i` or `i mod d` for the load, run only by the lanes with `i < n` when the program guards itself with
//! `n`; `d` and `n` are dwords of a constant buffer (a descriptor in unmodified user SGPRs read by `s_buffer_load_dword`).
//!
//! Sources: the AMD RDNA2 ISA (initial SGPR state of a compute shader: user data, then the workgroup id X when tgid_x_en is set;
//! VGPR0 is the thread id in the group; `V_CMPX_*` writes EXEC; `S_CBRANCH_EXECZ`; typed buffer loads and stores convert per the
//! descriptor's format and drop an out-of-range store, an out-of-range load returns 0; 8.1 Range Checking, Table 35) and the
//! unsigned remainder the AMDGPU backend of LLVM expands a 32-bit `urem` into (`AMDGPUCodeGenPrepare::expandDivRem32`: an
//! estimate of 2^32/d from `v_rcp_iflag_f32` scaled by 0x4F7FFFFE and converted, one Newton-Raphson round with `-d * z` and
//! `mulhi`, the quotient estimate `mulhi(x, z)`, the remainder `x - q * d`, and two conditional corrections `r >= d ? r - d : r`).
//! The expansion computes `x mod d` for every `x` and every `d > 0`; the proof here only recognises that exact dataflow and the
//! dispatch requires `d > 0`.

use super::compute::GuestRange;
use crate::gpu::desc::Vsharp;
use rdna::{Enc, Ext, Inst};

/// A dword of a constant buffer: the buffer is the V# in the four user SGPRs from `vs`, the dword at byte `off`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cb {
    pub vs: u16,
    pub off: u32,
}

/// What the program does, in terms of user data (every index below is a user SGPR number).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyShape {
    /// The first of the four user SGPRs holding the source descriptor, and the destination descriptor.
    pub src: u16,
    pub dst: u16,
    /// Components each element has (1 to 4): the load and the store move all of them.
    pub comps: u8,
    /// The load's element index is the lane's index `i` (None), or `i mod d` for the dword `d` of a constant buffer.
    pub modulus: Option<Cb>,
    /// Only the lanes with `i < n` run, for the dword `n` of a constant buffer (None: every lane).
    pub guard: Option<Cb>,
    /// The lane index is `(workgroup id X << shift) + thread id X`; the workgroup id X is SGPR `sys`.
    pub shift: u32,
    pub sys: u16,
}

/// A value the program can be proved to hold. Every stage of the remainder expansion carries the divisor it is a function of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Unknown,
    Const(u32),
    /// The word user SGPR `n` held at the start.
    User(u16),
    /// A system SGPR after the user data (the workgroup id X when enabled).
    Sys(u16),
    /// The thread id in the group, X dimension.
    Tid,
    /// `(Sys(sys) << shift) + Tid`.
    Lin { shift: u32, sys: u16 },
    /// A dword of a constant buffer (scalar).
    Cw(Cb),
    // The remainder expansion, in the order of its instructions (`d`: the divisor).
    /// `f32(d)`, `rcp_iflag`, `* 0x4F7FFFFE`, `u32(...)` (vector, the same in every lane).
    Cvt(Cb),
    Rcp(Cb),
    Scaled(Cb),
    Z(Cb),
    /// `0 - d`, `z` read by lane 0, `(0 - d) * z`, `mulhi(that, z)` (scalar).
    Neg(Cb),
    Zs(Cb),
    M1(Cb),
    M2(Cb),
    /// `z + m2`, `mulhi(.., x)`, `q * d` (vector).
    Rp(Cb),
    Q(Cb),
    Qd(Cb),
    /// `x - q * d` after `k` corrections: k = 0 is the estimate, k = 2 is `x mod d`.
    R(Cb, u8),
    /// `r - d` for the remainder after `k` corrections (vector).
    Sub(Cb, u8),
    /// VCC: `d <= r` for the remainder after `k` corrections.
    Cond(Cb, u8),
    /// The component `comp` of the element a typed load of the source descriptor read at index `idx`.
    Loaded { src: u16, idx: Idx, comp: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Idx {
    Lane,
    Mod(Cb),
}

const NO_BRANCH: &str = "copy_proof_branch_or_unlisted_scalar_op";
const UNLISTED: &str = "copy_proof_instruction_without_rule";
const NO_STORE: &str = "copy_proof_no_store";
const ONE_STORE: &str = "copy_proof_more_than_one_store";
const NO_LOAD: &str = "copy_proof_store_data_not_loaded";
const LOAD_FORM: &str = "copy_proof_load_form";
const STORE_FORM: &str = "copy_proof_store_form";
const STORE_INDEX: &str = "copy_proof_store_index_not_lane_index";
const LOAD_INDEX: &str = "copy_proof_load_index_not_lane_index_or_its_remainder";
const DESC: &str = "copy_proof_descriptor_not_user_data";
const MODIFIERS: &str = "copy_proof_instruction_modifiers";
const GUARD: &str = "copy_proof_guard_form";
const EXPANSION: &str = "copy_proof_remainder_expansion_differs";
const CBUF: &str = "copy_proof_constant_buffer_not_user_data";

/// `0x4F7FFFFE` is 2^32 - 512 as an f32, the scale of the reciprocal in the remainder expansion.
const RCP_SCALE: u32 = 0x4F7F_FFFE;

fn operand(code: u16, i: &Inst, sgpr: &[Sym], vgpr: &[Sym]) -> Sym {
    match code {
        0..=125 => sgpr[code as usize],
        128..=192 => Sym::Const((code - 128) as u32),
        193..=208 => Sym::Const((-((code - 192) as i32)) as u32),
        rdna::OP_LITERAL => i.lit.map_or(Sym::Unknown, Sym::Const),
        c if c >= rdna::OP_VGPR0 => vgpr[(c - rdna::OP_VGPR0) as usize],
        _ => Sym::Unknown,
    }
}

/// The proof for a decoded program run with `user_sgprs` words of user data.
pub fn prove(insts: &[Inst], user_sgprs: u16) -> Result<CopyShape, &'static str> {
    let mut sgpr = vec![Sym::Unknown; 128];
    for (n, s) in sgpr.iter_mut().enumerate().take(106) {
        *s = if (n as u16) < user_sgprs { Sym::User(n as u16) } else { Sym::Sys(n as u16) };
    }
    let mut vgpr = vec![Sym::Unknown; 256];
    vgpr[0] = Sym::Tid;
    let last_pc = insts.last().map(|i| i.pc).ok_or(NO_STORE)?;
    let desc_ok = |sgpr: &[Sym], at: u16| at + 4 <= 106 && (0..4).all(|k| sgpr[at as usize + k] == Sym::User(at + k as u16));
    let mut lin: Option<Sym> = None;
    let mut guard: Option<Cb> = None;
    let mut branched = false;
    let mut shape: Option<CopyShape> = None;
    let mut ended = false;
    for i in insts {
        if ended {
            return Err(NO_BRANCH);
        }
        let name = i.name().ok_or(UNLISTED)?;
        let plain = |i: &Inst| i.ext == Ext::None;
        let vop3_plain = |i: &Inst| i.vop3_abs() == 0 && i.vop3_neg() == 0 && !i.vop3_clamp() && i.vop3_omod() == 0 && i.vop3_opsel() == 0;
        match (i.enc, name) {
            (Enc::Sopp, "s_endpgm") => ended = true,
            (Enc::Sopp, "s_nop" | "s_waitcnt" | "s_inst_prefetch") | (Enc::Sopk, "s_waitcnt_vscnt" | "s_waitcnt_vmcnt") => {}
            // The lanes the guard turned off skip to the end of the program (RDNA2 ISA: S_CBRANCH_EXECZ branches when EXEC is zero).
            (Enc::Sopp, "s_cbranch_execz") => {
                if guard.is_none() || branched || i.branch_target() != Some(last_pc) {
                    return Err(NO_BRANCH);
                }
                branched = true;
            }
            (Enc::Sopp, _) => return Err(NO_BRANCH),
            (Enc::Vop3, "v_lshl_add_u32") => {
                if !vop3_plain(i) {
                    return Err(MODIFIERS);
                }
                let (a, b, c) = (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr), operand(i.src(2), i, &sgpr, &vgpr));
                vgpr[i.vdst() as usize] = match (a, b, c) {
                    (Sym::Sys(sys), Sym::Const(k), Sym::Tid) if k < 32 && lin.is_none() => {
                        lin = Some(Sym::Lin { shift: k, sys });
                        Sym::Lin { shift: k, sys }
                    }
                    _ => Sym::Unknown,
                };
            }
            (Enc::Smem, "s_buffer_load_dword") => {
                let at = i.smem_sbase();
                if !desc_ok(&sgpr, at) || i.smem_offset() < 0 || !matches!(i.smem_soffset(), 128 | rdna::OP_NULL) {
                    return Err(CBUF);
                }
                let d = i.sdst() as usize;
                if d >= 106 + 2 {
                    return Err(UNLISTED);
                }
                sgpr[d] = Sym::Cw(Cb { vs: at, off: i.smem_offset() as u32 });
            }
            (Enc::Vopc, "v_cmpx_gt_u32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                let (a, b) = (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr));
                match (a, b, lin) {
                    // EXEC := n > i: the lanes with i < n stay on. VCC is not written (RDNA2 ISA: V_CMPX writes EXEC).
                    (Sym::Cw(n), l, Some(lin)) if l == lin && guard.is_none() && !branched => guard = Some(n),
                    _ => return Err(GUARD),
                }
            }
            (Enc::Vop1, "v_cvt_f32_u32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                vgpr[i.vdst() as usize] = match operand(i.src(0), i, &sgpr, &vgpr) {
                    Sym::Cw(d) => Sym::Cvt(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Sop2, "s_sub_i32") => {
                sgpr[(i.sdst() as usize).min(127)] = match (operand(i.ssrc0(), i, &sgpr, &vgpr), operand(i.ssrc1(), i, &sgpr, &vgpr)) {
                    (Sym::Const(0), Sym::Cw(d)) => Sym::Neg(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop1, "v_rcp_iflag_f32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                vgpr[i.vdst() as usize] = match operand(i.src(0), i, &sgpr, &vgpr) {
                    Sym::Cvt(d) => Sym::Rcp(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop2, "v_mul_f32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                vgpr[i.vdst() as usize] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr)) {
                    (Sym::Const(RCP_SCALE), Sym::Rcp(d)) => Sym::Scaled(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop1, "v_cvt_u32_f32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                vgpr[i.vdst() as usize] = match operand(i.src(0), i, &sgpr, &vgpr) {
                    Sym::Scaled(d) => Sym::Z(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop1, "v_readfirstlane_b32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                // The destination field names an SGPR. The value is the same in every lane (a function of `d`).
                sgpr[(i.vdst() as usize).min(127)] = match operand(i.src(0), i, &sgpr, &vgpr) {
                    Sym::Z(d) => Sym::Zs(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Sop2, "s_mul_i32") => {
                sgpr[(i.sdst() as usize).min(127)] = match (operand(i.ssrc0(), i, &sgpr, &vgpr), operand(i.ssrc1(), i, &sgpr, &vgpr)) {
                    (Sym::Neg(d), Sym::Zs(e)) if d == e => Sym::M1(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Sop2, "s_mul_hi_u32") => {
                sgpr[(i.sdst() as usize).min(127)] = match (operand(i.ssrc0(), i, &sgpr, &vgpr), operand(i.ssrc1(), i, &sgpr, &vgpr)) {
                    (Sym::M1(d), Sym::Zs(e)) if d == e => Sym::M2(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop2, "v_add_u32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                vgpr[i.vdst() as usize] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr)) {
                    (Sym::M2(d), Sym::Z(e)) if d == e => Sym::Rp(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop3, "v_mul_hi_u32") => {
                if !vop3_plain(i) {
                    return Err(MODIFIERS);
                }
                vgpr[i.vdst() as usize] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr), lin) {
                    (Sym::Rp(d), l, Some(lin)) if l == lin => Sym::Q(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop3, "v_mul_lo_u32") => {
                if !vop3_plain(i) {
                    return Err(MODIFIERS);
                }
                vgpr[i.vdst() as usize] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr)) {
                    (Sym::Cw(d), Sym::Q(e)) if d == e => Sym::Qd(d),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop2, "v_sub_u32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                // D = S0 - S1: the lane index minus `q * d`.
                vgpr[i.vdst() as usize] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr), lin) {
                    (l, Sym::Qd(d), Some(lin)) if l == lin => Sym::R(d, 0),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vopc, "v_cmp_le_u32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                // VCC := S0 <= S1, that is `d <= r`.
                sgpr[106] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr)) {
                    (Sym::Cw(d), Sym::R(e, k)) if d == e => Sym::Cond(d, k),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop2, "v_subrev_u32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                // D = S1 - S0: `r - d`.
                vgpr[i.vdst() as usize] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr)) {
                    (Sym::Cw(d), Sym::R(e, k)) if d == e => Sym::Sub(d, k),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Vop2, "v_cndmask_b32") => {
                if !plain(i) {
                    return Err(MODIFIERS);
                }
                // D = VCC ? S1 : S0.
                vgpr[i.vdst() as usize] = match (operand(i.src(0), i, &sgpr, &vgpr), operand(i.src(1), i, &sgpr, &vgpr), sgpr[106]) {
                    (Sym::R(d, k), Sym::Sub(e, j), Sym::Cond(f, m)) if d == e && d == f && k == j && k == m && k < 2 => Sym::R(d, k + 1),
                    _ => Sym::Unknown,
                };
            }
            (Enc::Mubuf, n) if n.starts_with("buffer_load_format_") || n.starts_with("buffer_store_format_") => {
                let store = n.starts_with("buffer_store");
                let comps = match &n[if store { "buffer_store_format_".len() } else { "buffer_load_format_".len() }..] {
                    "x" => 1u16,
                    "xy" => 2,
                    "xyz" => 3,
                    "xyzw" => 4,
                    _ => return Err(if store { STORE_FORM } else { LOAD_FORM }),
                };
                let form = if store { STORE_FORM } else { LOAD_FORM };
                if !i.buf_idxen() || i.buf_offen() || i.buf_offset() != 0 || !matches!(i.buf_soffset(), 128 | rdna::OP_NULL) {
                    return Err(form);
                }
                let desc = i.buf_srsrc();
                if !desc_ok(&sgpr, desc) {
                    return Err(DESC);
                }
                let at = operand(rdna::OP_VGPR0 + i.buf_vaddr(), i, &sgpr, &vgpr);
                if !store {
                    // The load: its data registers hold the components of the element at the index.
                    let idx = match at {
                        l if Some(l) == lin => Idx::Lane,
                        Sym::R(d, 2) => Idx::Mod(d),
                        _ => return Err(LOAD_INDEX),
                    };
                    if i.vdst() as usize + comps as usize > 256 {
                        return Err(LOAD_FORM);
                    }
                    for k in 0..comps as usize {
                        vgpr[i.vdst() as usize + k] = Sym::Loaded { src: desc, idx, comp: k as u8 };
                    }
                } else {
                    if shape.is_some() {
                        return Err(ONE_STORE);
                    }
                    if Some(at) != lin {
                        return Err(STORE_INDEX);
                    }
                    let mut from: Option<(u16, Idx)> = None;
                    for k in 0..comps as usize {
                        match vgpr[(i.vdst() as usize + k).min(255)] {
                            Sym::Loaded { src, idx, comp } if comp as usize == k && from.is_none_or(|f| f == (src, idx)) => from = Some((src, idx)),
                            _ => return Err(NO_LOAD),
                        }
                    }
                    let (src, idx) = from.ok_or(NO_LOAD)?;
                    let Some(Sym::Lin { shift, sys }) = lin else { return Err(STORE_INDEX) };
                    shape = Some(CopyShape { src, dst: desc, comps: comps as u8, modulus: if let Idx::Mod(d) = idx { Some(d) } else { None }, guard, shift, sys });
                }
            }
            _ => return Err(UNLISTED),
        }
    }
    if !ended {
        return Err(NO_BRANCH);
    }
    // A guard branches around the rest of the program: the branch must have been taken for the lanes it turned off.
    let s = shape.ok_or(NO_STORE)?;
    if s.guard.is_some() && !branched {
        return Err(GUARD);
    }
    Ok(s)
}

/// What one dispatch of a proved program stores: the destination range, and for each element where its words come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Copied {
    /// The destination bytes the dispatch writes (`elements * stride` of them).
    pub dst: GuestRange,
    /// Bytes of one element (4 * components).
    pub elem: u64,
    /// Destination element `e` holds source element `e` (None), or `e mod m`.
    pub modulus: Option<u64>,
    pub src_base: u64,
    /// The source bytes the dispatch reads.
    pub src: GuestRange,
}

/// The dispatch's refusal names, one each.
pub mod why {
    pub const USER_SHORT: &str = "copy_user_data_short";
    pub const FORMAT: &str = "copy_format_not_32_bit_integer_components";
    pub const SWIZZLE: &str = "copy_descriptor_swizzled_components";
    pub const ADDRESSING: &str = "copy_descriptor_thread_id_or_swizzled_addressing";
    pub const UNCHECKED: &str = "copy_descriptor_indices_not_checked";
    pub const STRIDE: &str = "copy_components_do_not_fill_stride";
    pub const LAUNCH: &str = "copy_launch_not_one_dimensional_whole_groups";
    pub const GROUP_SIZE: &str = "copy_group_size_not_the_index_shift";
    pub const WORKGROUP_ID: &str = "copy_workgroup_id_register_differs";
    pub const EMPTY: &str = "copy_empty";
    pub const CONSTANT_BUFFER: &str = "copy_constant_buffer_dword_not_in_range";
    pub const CONSTANT_UNREAD: &str = "copy_constant_buffer_dword_not_known";
    pub const MODULUS_ZERO: &str = "copy_modulus_zero";
    pub const SOURCE_RANGE: &str = "copy_source_index_out_of_range";
    pub const OVERLAP: &str = "copy_source_and_destination_overlap";
    pub const TOO_LARGE: &str = "copy_destination_too_large_to_forward";
}

/// The most destination bytes one forwarded copy may name: a descriptor heap or a table, not a buffer of data. The forward is
/// evaluated where a word is read, so the size costs nothing per dispatch; the bound only keeps the interval map small.
pub const FORWARD_BYTES_MAX: u64 = 64 << 20;

/// The destination and source ranges of one dispatch of a proved program. `user`: the dispatch's user data; `rsrc2`: its
/// COMPUTE_PGM_RSRC2; `groups` and `local`: the launch; `whole_groups`: the thread count the launch asked for is a whole number
/// of groups and no start offset was set. `word`: a dword of memory the walk holds (a constant buffer's), or why it does not.
pub fn dispatch_copy(shape: &CopyShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool, word: &dyn Fn(u64) -> Result<u32, &'static str>) -> Result<Copied, &'static str> {
    let (s, d) = (shape.src as usize, shape.dst as usize);
    if user.len() < s + 4 || user.len() < d + 4 {
        return Err(why::USER_SHORT);
    }
    let (sv, dv) = (Vsharp::decode(&user[s..s + 4]), Vsharp::decode(&user[d..d + 4]));
    let n = shape.comps as u32;
    for v in [&sv, &dv] {
        // 32-bit integer components convert to themselves (RDNA2 ISA, typed buffer loads and stores); a float is not proven to
        // keep every bit (a NaN payload), so it is not a copy.
        let f = rdna::format::gfx10(v.format as u16).ok_or(why::FORMAT)?;
        if f.components() as u32 != n || f.bits.iter().take(n as usize).any(|&b| b != 32) || f.num.is_float() {
            return Err(why::FORMAT);
        }
        // Component k of the element is the descriptor's component k (selects 4 + k, RDNA2 ISA: DST_SEL).
        if (0..n).any(|k| (v.dst_sel >> (3 * k)) & 7 != 4 + k as u16) {
            return Err(why::SWIZZLE);
        }
        if v.add_tid || v.raw[1] >> 30 != 0 {
            return Err(why::ADDRESSING);
        }
        if v.oob_select > 1 {
            return Err(why::UNCHECKED);
        }
        if v.stride != 4 * n {
            return Err(why::STRIDE);
        }
    }
    let lx = local[0].max(1);
    if !whole_groups || groups[1] > 1 || groups[2] > 1 || local[1] > 1 || local[2] > 1 || !lx.is_power_of_two() {
        return Err(why::LAUNCH);
    }
    if lx.trailing_zeros() != shape.shift {
        return Err(why::GROUP_SIZE);
    }
    if rsrc2 & (1 << 7) == 0 || ((rsrc2 >> 1) & 0x1F) as u16 != shape.sys {
        return Err(why::WORKGROUP_ID);
    }
    let cb = |c: Cb| -> Result<u32, &'static str> {
        let at = c.vs as usize;
        if user.len() < at + 4 {
            return Err(why::USER_SHORT);
        }
        let v = Vsharp::decode(&user[at..at + 4]);
        if v.add_tid || v.raw[1] >> 30 != 0 {
            return Err(why::ADDRESSING);
        }
        // A scalar buffer load reads inside the descriptor's range (RDNA2 ISA 8.1, Table 35); outside it the load returns 0, which no
        // copy is built on.
        let bytes = v.isa_bytes().ok_or(why::CONSTANT_BUFFER)?;
        if u64::from(c.off) + 4 > bytes {
            return Err(why::CONSTANT_BUFFER);
        }
        word(v.base + u64::from(c.off)).map_err(|_| why::CONSTANT_UNREAD)
    };
    let threads = u64::from(groups[0]) * u64::from(lx);
    let mut elements = threads.min(u64::from(dv.num_records));
    if let Some(g) = shape.guard {
        elements = elements.min(u64::from(cb(g)?));
    }
    if elements == 0 {
        return Err(why::EMPTY);
    }
    let modulus = match shape.modulus {
        Some(m) => {
            let m = u64::from(cb(m)?);
            if m == 0 {
                return Err(why::MODULUS_ZERO);
            }
            Some(m)
        }
        None => None,
    };
    let last = modulus.map_or(elements, |m| m.min(elements)) - 1;
    if last >= u64::from(sv.num_records) {
        return Err(why::SOURCE_RANGE);
    }
    let elem = 4 * u64::from(n);
    let dst = GuestRange { base: dv.base, len: elements * elem };
    let src = GuestRange { base: sv.base, len: (last + 1) * elem };
    if dst.len > FORWARD_BYTES_MAX {
        return Err(why::TOO_LARGE);
    }
    if dst.base < src.base + src.len && src.base < dst.base + dst.len {
        return Err(why::OVERLAP);
    }
    Ok(Copied { dst, elem, modulus, src_base: sv.base, src })
}

impl Copied {
    /// The address of the source dword the destination dword at `addr` holds, for `addr` in the destination.
    pub fn source_of(&self, addr: u64) -> u64 {
        let off = addr - self.dst.base;
        let (e, within) = (off / self.elem, off % self.elem);
        let j = self.modulus.map_or(e, |m| e % m);
        self.src_base + j * self.elem + within
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The game's descriptor copy program as its code holds it (38 dwords): `dst[i] = src[i mod d]` for `i < n`, `n` and `d` the
    /// first two dwords of the constant buffer in user SGPRs 8 to 11, the source V# in 0 to 3, the destination V# in 4 to 7.
    const KERNEL: [u32; 38] = [
        0xbfa00002, 0xd7460000, 0x04010c0c, 0xf4201a84, 0xfa000000, 0xbf8cc07f, 0x7da8006a, 0xbf88001d, 0xf4200204, 0xfa000004, 0xbf8cc07f, 0x7e020c08, 0x81ea0880, 0x7e025701, 0x100202ff, 0x4f7ffffe,
        0x7e020f01, 0x7ed60501, 0x936a6b6a, 0x9aea6b6a, 0x4a02026a, 0xd56a0001, 0x00020101, 0xd5690001, 0x00020208, 0x4c020300, 0x7d860208, 0x4e040208, 0x02020501, 0x7d860208, 0x4e040208, 0x02020501,
        0xe0002000, 0x80000101, 0xbf8c3f70, 0xe0102000, 0x80010100, 0xbf810000,
    ];

    fn insts(w: &[u32]) -> Vec<Inst> {
        rdna::decode_program(w).unwrap()
    }

    #[test]
    fn the_proof_accepts_the_remainder_copy_kernel() {
        let s = prove(&insts(&KERNEL), 12).unwrap();
        assert_eq!(s, CopyShape { src: 0, dst: 4, comps: 1, modulus: Some(Cb { vs: 8, off: 4 }), guard: Some(Cb { vs: 8, off: 0 }), shift: 6, sys: 12 });
    }

    #[test]
    fn the_proof_rejects_a_changed_program() {
        // A different scale in the reciprocal: the expansion is not the one that computes the remainder.
        let mut w = KERNEL;
        w[15] = 0x4f7ffffd;
        let s = prove(&insts(&w), 12);
        assert!(s.is_err());
        // The load index is the lane index (no remainder): a plain copy, still proven, with no modulus.
        let mut w = KERNEL.to_vec();
        // load: vaddr v0 instead of v1.
        w[32] = 0xe0002000;
        w[33] = 0x80000100;
        let s = prove(&insts(&w), 12).unwrap();
        assert_eq!(s.modulus, None);
        // The store index is not the lane index.
        let mut w = KERNEL.to_vec();
        w[36] = 0x80010101;
        assert!(prove(&insts(&w), 12).is_err());
        // The user data count moves the descriptors' registers: the proof needs them unmodified user SGPRs.
        assert!(prove(&insts(&KERNEL), 8).is_err());
    }

    /// V# of a 32-bit unsigned integer, one component, stride 4, `n` records, component x selected.
    fn vs(base: u64, n: u32) -> [u32; 4] {
        [base as u32, ((base >> 32) as u32 & 0xFFF) | (4 << 16), n, 0x004 | (20 << 12)]
    }

    fn user(src: [u32; 4], dst: [u32; 4], cb: [u32; 4]) -> Vec<u32> {
        let mut u = src.to_vec();
        u.extend(dst);
        u.extend(cb);
        u
    }

    const RSRC2: u32 = (12 << 1) | (1 << 7);

    #[test]
    fn a_dispatch_gives_the_copied_range_and_where_each_word_comes_from() {
        let s = prove(&insts(&KERNEL), 12).unwrap();
        let cb = [0x1000, 16 << 16, 1, 0x4dfac];
        let u = user(vs(0x20_0000, 100), vs(0x10_0000, 180), cb);
        let mem = |a: u64| -> Result<u32, &'static str> {
            match a {
                0x1000 => Ok(180),
                0x1004 => Ok(72),
                _ => Err("unknown"),
            }
        };
        // 3 groups of 64 lanes: 192 lanes, 180 records, n = 180: 180 elements; the source index is `i mod 72`.
        let c = dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap();
        assert_eq!((c.dst, c.src, c.modulus), (GuestRange { base: 0x10_0000, len: 720 }, GuestRange { base: 0x20_0000, len: 288 }, Some(72)));
        assert_eq!(c.source_of(0x10_0000), 0x20_0000);
        assert_eq!(c.source_of(0x10_0000 + 4 * 73), 0x20_0000 + 4);
        // The guard cuts the copy; a modulus past the source range is refused; a zero modulus is refused.
        let mem2 = |a: u64| -> Result<u32, &'static str> { Ok(if a == 0x1000 { 10 } else { 72 }) };
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem2).unwrap().dst.len, 40);
        let u2 = user(vs(0x20_0000, 50), vs(0x10_0000, 180), cb);
        assert_eq!(dispatch_copy(&s, &u2, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::SOURCE_RANGE);
        let mem3 = |a: u64| -> Result<u32, &'static str> { Ok(if a == 0x1000 { 180 } else { 0 }) };
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem3).unwrap_err(), why::MODULUS_ZERO);
        // A word the walk does not hold, an overlap, a float format, another launch.
        let none = |_: u64| -> Result<u32, &'static str> { Err("unknown") };
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [64, 1, 1], true, &none).unwrap_err(), why::CONSTANT_UNREAD);
        let u3 = user(vs(0x10_0100, 100), vs(0x10_0000, 180), cb);
        assert_eq!(dispatch_copy(&s, &u3, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::OVERLAP);
        let mut u4 = u.clone();
        u4[3] = 0x004 | (22 << 12);
        assert_eq!(dispatch_copy(&s, &u4, RSRC2, [3, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::FORMAT);
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 1, 1], [32, 1, 1], true, &mem).unwrap_err(), why::GROUP_SIZE);
        assert_eq!(dispatch_copy(&s, &u, RSRC2, [3, 2, 1], [64, 1, 1], true, &mem).unwrap_err(), why::LAUNCH);
        assert_eq!(dispatch_copy(&s, &u, (11 << 1) | (1 << 7), [3, 1, 1], [64, 1, 1], true, &mem).unwrap_err(), why::WORKGROUP_ID);
    }
}
