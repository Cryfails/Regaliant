//! What a stored compute program's own code does with the launch state four COMPUTE_PGM_* fields set up (rows covcomp sh-0227 PRIV,
//! sh-0223 FWD_PROGRESS, sh-0234 SCRATCH_EN, sh-0276 SHARED_VGPR_CNT).
//!
//! The scan runs once when a program is added to the store (`ComputeIndex::insert`), over the decoded code, and the answer rides on the
//! program record (`CsProgram::uses`) like the VGPR extent does. A dispatch pays three register reads, three masks and one compare when
//! every one of the four fields is zero (every dispatch of the saved frames); a nonzero field costs one more field test and one compare
//! on the record. Nothing in this file reads guest memory or the device.
//!
//! Sources (primary text, quoted by the rule that uses them):
//! * RDNA2 ISA 3.10 (Trap and Exception registers) and Table 3 (STATUS.PRIV: "Privileged mode. Can only be active when in the trap handler.
//!   Gives write access to the TTMP, TMA, and TBA registers."), S_SETHALT ("The halt flag is ignored while PRIV == 1"), S_TRAP and S_RFE_B64.
//! * RDNA2 ISA 3.12.2 (the compute SGPR order: user data, threadgroup ids, the thread group size word, then "Scratch offset (in bytes)"
//!   enabled by COMPUTE_PGM_RSRC2.scratch_en) and 9.8 (scratch space).
//! * LLVM AMDGPUUsage compute_pgm_rsrc1 FWD_PROGRESS ("If 0 execute SIMD wavefronts using oldest first policy. If 1 execute SIMD
//!   wavefronts to ensure wavefronts will make some forward progress").

use rdna::{Enc, Inst};

/// The scalar registers TTMP0..TTMP15 (RDNA2 ISA 6.2 Table 20: operand codes 108 to 123, "Trap handler temps (privileged)").
const TTMP: std::ops::RangeInclusive<u32> = 108..=123;
/// The hardware register id of MODE in `s_getreg_b32` / `s_setreg_b32` (RDNA2 ISA 5.8 hwreg table; `translate::floatmode`).
const HWREG_MODE: u32 = 1;

/// What the code of a program does with the state the four fields set up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Uses {
    /// An instruction names a trap temporary (TTMP0..15) as an operand, or moves a scalar register by an M0 index (which can reach one).
    pub names_ttmp: bool,
    /// An instruction reads or writes a hardware register other than MODE (`s_getreg`, `s_setreg`: STATUS holds PRIV), or is one of
    /// `s_sethalt`, `s_rfe_b64` (the instructions whose action depends on PRIV, ISA 4.1).
    pub reads_hw_state: bool,
    /// An instruction reads the scratch offset SGPR (named as an operand, 64-bit and wide tuples included) or addresses a private
    /// (scratch) segment (SCRATCH encoding, FLAT encoding: its aperture check can land in scratch, ISA 9.8), or indexes SGPRs by M0.
    pub scratch_touched: bool,
    /// The program has a backward branch whose loop body (the instructions from the branch target to the branch) reads memory (any
    /// scalar, vector, image, flat or local-data read or atomic): the shape of a wave waiting for a value another wave writes.
    pub memory_read_loop: bool,
}

/// The SGPR index of the scratch offset: after the user data, the enabled threadgroup ids and the thread group size word (ISA 3.12.2).
pub fn scratch_sgpr_index(rsrc2: u32) -> u32 {
    let user = (rsrc2 >> 1) & 0x1F;
    let tgid = (rsrc2 >> 7) & 7;
    let tg_size = (rsrc2 >> 10) & 1;
    user + tgid.count_ones() + tg_size
}

/// The scan of a program's decoded words under the header's COMPUTE_PGM_RSRC2 (the scratch offset's index depends on it). A program that
/// does not decode is named, and the fields that need the scan then refuse by that name.
pub fn uses_of_words(words: &[u32], rsrc2: u32) -> Result<Uses, &'static str> {
    let insts = rdna::decode_program(words).map_err(|_| "program_use_decode_failed")?;
    Ok(uses_of(&insts, rsrc2))
}

/// `uses_of_words` of decoded instructions.
pub fn uses_of(insts: &[Inst], rsrc2: u32) -> Uses {
    let scratch = scratch_sgpr_index(rsrc2);
    let mut u = Uses::default();
    for i in insts {
        let name = i.base_name().unwrap_or("");
        if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") || name.starts_with("s_subvector") {
            u.names_ttmp = true;
            u.scratch_touched = true;
        }
        if matches!(name, "s_sethalt" | "s_rfe_b64") {
            u.reads_hw_state = true;
        }
        if matches!(name, "s_getreg_b32" | "s_setreg_b32" | "s_setreg_imm32_b32") {
            // SIMM16 [5:0] is the register id, [10:6] the offset, [15:11] size - 1 (RDNA2 ISA 5.8; `floatmode::HwReg`).
            if u32::from(i.simm16()) & 0x3F != HWREG_MODE {
                u.reads_hw_state = true;
            }
        }
        if matches!(i.enc, Enc::Scratch | Enc::Flat) {
            u.scratch_touched = true;
        }
        scalar_operands(i, name, &mut |base, width| {
            let end = base + width;
            if base <= *TTMP.end() && end > *TTMP.start() {
                u.names_ttmp = true;
            }
            if base <= scratch && scratch < end {
                u.scratch_touched = true;
            }
        });
    }
    u.memory_read_loop = memory_read_loop(insts);
    u
}

fn is_memory_read(i: &Inst) -> bool {
    let name = i.base_name().unwrap_or("");
    match i.enc {
        Enc::Smem | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => {
            !(name.contains("store") || name.contains("write")) || name.contains("atomic")
        }
        Enc::Ds => !(name.starts_with("ds_write") || name.starts_with("ds_store")),
        _ => false,
    }
}

fn memory_read_loop(insts: &[Inst]) -> bool {
    insts.iter().any(|b| {
        let Some(target) = b.branch_target() else { return false };
        // A backward branch (or a branch to itself): the body is every instruction from the target up to the branch.
        if target > b.pc {
            return false;
        }
        insts.iter().any(|i| i.pc >= target && i.pc <= b.pc && is_memory_read(i))
    })
}

/// How many SGPRs a scalar operand of this instruction spans: 2 for a 64-bit name, the trailing `x<n>` of a scalar load, else 1.
fn width_of(name: &str) -> u32 {
    if let Some(n) = name.rsplit_once('x').and_then(|(_, n)| n.parse::<u32>().ok()) {
        return n.clamp(1, 16);
    }
    if name.contains("64") { 2 } else { 1 }
}

/// Every scalar-register operand field of the instruction as (first register, registers spanned). Operand codes at or above 106 that
/// are not registers (inline constants, the literal marker, VCC, M0, EXEC) are passed on and fall outside the ranges the callers test.
/// Wider than the instruction's real span where the name does not say (a larger span can only add a name, never hide one).
fn scalar_operands(i: &Inst, name: &str, f: &mut impl FnMut(u32, u32)) {
    let w = width_of(name);
    let code = |c: u16| u32::from(c);
    match i.enc {
        Enc::Sop2 => {
            f(code(i.sdst()), w);
            f(code(i.ssrc0()), w);
            f(code(i.ssrc1()), w);
        }
        Enc::Sop1 => {
            f(code(i.sdst()), w);
            f(code(i.ssrc0()), w);
        }
        Enc::Sopk => f(code(i.sdst()), w),
        Enc::Sopc => {
            f(code(i.ssrc0()), w);
            f(code(i.ssrc1()), w);
        }
        Enc::Sopp => {}
        Enc::Smem => {
            f(code(i.sdst()), w.max(1));
            f(code(i.smem_sbase()), if name.contains("buffer") { 4 } else { 2 });
            f(code(i.smem_soffset()), 1);
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
            f(code(i.src(0)), w);
            if name.contains("readlane") || name.contains("readfirstlane") || name.contains("writelane") {
                f(code(i.vdst()), 2);
            }
        }
        Enc::Vop3 | Enc::Vop3p => {
            for k in 0..3 {
                f(code(i.src(k)), w);
            }
            if name.starts_with("v_cmp") || i.is_vop3b() || name.contains("readlane") || name.contains("readfirstlane") {
                f(code(i.vdst()), 2);
                f(code(i.vop3_sdst()), 2);
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            f(code(i.buf_srsrc()), 4);
            f(code(i.buf_soffset()), 1);
        }
        Enc::Mimg => {
            f(code(i.mimg_srsrc()), 8);
            f(code(i.mimg_ssamp()), 4);
        }
        Enc::Flat | Enc::Global | Enc::Scratch => f(code(i.flat_saddr()), 2),
        Enc::Ds | Enc::Vintrp | Enc::Exp => {}
    }
    // SDWA compares write an SGPR pair named in the extension dword.
    if let Some(s) = i.sdwa_sdst() {
        f(code(s), 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 0xBF81_0000;

    fn s_mov_b32(dst: u32, src: u32) -> u32 {
        0xBE80_0300 | (dst << 16) | src
    }

    fn scan(words: &[u32], rsrc2: u32) -> Uses {
        uses_of_words(words, rsrc2).expect("decodes")
    }

    #[test]
    fn scratch_offset_follows_user_data_ids_and_group_size_word() {
        // ISA 3.12.2 order: user data, tgid x/y/z, thread group size word, scratch offset.
        assert_eq!(scratch_sgpr_index(2 << 1), 2);
        assert_eq!(scratch_sgpr_index(16 << 1), 16);
        assert_eq!(scratch_sgpr_index((2 << 1) | (7 << 7)), 5);
        assert_eq!(scratch_sgpr_index((2 << 1) | (1 << 8)), 3);
        assert_eq!(scratch_sgpr_index((16 << 1) | (7 << 7) | (1 << 10)), 20);
    }

    #[test]
    fn ttmp_operand_sets_names_ttmp_and_a_plain_sgpr_does_not() {
        // s_mov_b32 s5, s6 (no TTMP); s_mov_b32 ttmp3, s6; s_mov_b32 s5, ttmp15.
        assert!(!scan(&[s_mov_b32(5, 6), END], 0).names_ttmp);
        assert!(scan(&[s_mov_b32(111, 6), END], 0).names_ttmp);
        assert!(scan(&[s_mov_b32(5, 123), END], 0).names_ttmp);
        // 124 is M0, 107 is VCC_HI: not trap temporaries.
        assert!(!scan(&[s_mov_b32(124, 107), END], 0).names_ttmp);
    }

    #[test]
    fn scratch_sgpr_named_only_when_that_register_is_an_operand() {
        // user_sgpr 2 -> the scratch offset is s2.
        let rsrc2 = 2 << 1;
        assert!(scan(&[s_mov_b32(7, 2), END], rsrc2).scratch_touched);
        assert!(!scan(&[s_mov_b32(7, 3), END], rsrc2).scratch_touched);
        // with the three group ids on the offset moves to s5.
        let rsrc2 = (2 << 1) | (7 << 7);
        assert!(!scan(&[s_mov_b32(7, 2), END], rsrc2).scratch_touched);
        assert!(scan(&[s_mov_b32(7, 5), END], rsrc2).scratch_touched);
    }

    #[test]
    fn plain_straight_line_code_has_no_memory_read_loop() {
        assert!(!scan(&[s_mov_b32(5, 6), END], 0).memory_read_loop);
        // s_branch to itself (offset -1): a loop with no memory read.
        assert!(!scan(&[0xBF82_FFFF, END], 0).memory_read_loop);
    }
}
