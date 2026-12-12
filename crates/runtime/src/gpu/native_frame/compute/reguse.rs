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
    /// An instruction names a trap temporary (TTMP0..15, operand codes 108 to 123) as a source operand: the value it reads is the trap handler's
    /// (`{TTMP1, TTMP0}` is written by a taken trap, RDNA2 ISA 3.10), and a launch gives them none (ISA 3.12).
    pub ttmp_read: bool,
    /// An instruction names a trap temporary as a destination: with PRIV clear the write is ignored (ISA 3.10: "When not privileged, writes to these are
    /// ignored"), and the translation of a compute stage drops it (`T::set_sreg`).
    pub ttmp_write: bool,
    /// An instruction reads or writes a hardware register other than MODE (`s_getreg`, `s_setreg`: STATUS holds PRIV), or is one of
    /// `s_sethalt`, `s_rfe_b64` (the instructions whose action depends on PRIV, ISA 4.1).
    pub reads_hw_state: bool,
    /// An instruction reads the scratch offset SGPR (named as an operand, 64-bit and wide tuples included) or addresses a private
    /// (scratch) segment (SCRATCH encoding, FLAT encoding: its aperture check can land in scratch, ISA 9.8), or indexes SGPRs by M0.
    pub scratch_touched: bool,
    /// The program has a backward branch whose loop body (the instructions from the branch target to the branch) reads memory (any
    /// scalar, vector, image, flat or local-data read or atomic): the shape of a wave waiting for a value another wave writes.
    pub memory_read_loop: bool,
    /// Which invocations of a group share a wave can change a result of the program: it reads another lane (`rdna::cross_lane`: a lane read,
    /// a DPP form, a permlane, `ds_swizzle`, `ds_permute`, `ds_bpermute`), counts lanes (`v_mbcnt_*`), writes one lane (`v_writelane_*`), appends
    /// or consumes through the wave (`ds_append`, `ds_consume`), or reads a mask value (a compare's lane mask read as data,
    /// `rdna::wavemask::reads_mask_values_except`, for either wave size). Census only since covcomp3 (705 of 8981 programs of the game): a partial last
    /// group is packed as every group is (`rdna::translate::partial_tail`, best evidence `partial_group_packed`), so no launch is refused for it.
    pub lane_layout: bool,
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
        scalar_operands(i, name, &mut |base, width, dest| {
            let end = base + width;
            if base <= *TTMP.end() && end > *TTMP.start() {
                u.names_ttmp = true;
                if dest { u.ttmp_write = true } else { u.ttmp_read = true }
            }
            if base <= scratch && scratch < end {
                u.scratch_touched = true;
            }
        });
    }
    u.memory_read_loop = memory_read_loop(insts);
    u.lane_layout = lane_layout(insts);
    u
}

/// The `Uses::lane_layout` scan: one pass over the decoded code, at store build.
fn lane_layout(insts: &[Inst]) -> bool {
    let none = rdna::HashSet::<u32>::default();
    insts.iter().any(|i| {
        let name = i.base_name().unwrap_or("");
        rdna::cross_lane(i)
            || name.starts_with("v_mbcnt_")
            || name.starts_with("v_writelane_")
            || name.starts_with("v_permlane")
            || name.starts_with("v_readlane_")
            || name.starts_with("v_readfirstlane_")
            || matches!(name, "ds_append" | "ds_consume" | "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32")
    }) || [false, true].into_iter().any(|wave64| rdna::wavemask::reads_mask_values_except(insts, wave64, &none))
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

/// Every scalar-register operand field of the instruction as (first register, registers spanned, is a destination only). Operand codes at or
/// above 106 that are not registers (inline constants, the literal marker, VCC, M0, EXEC) are passed on and fall outside the ranges the callers
/// test. Wider than the instruction's real span where the name does not say (a larger span can only add a name, never hide one); a field
/// is a destination only where the encoding says it is written and never read (RDNA2 ISA SOP1/SOP2/SOPK/SMEM/VOP3 field tables).
fn scalar_operands(i: &Inst, name: &str, f: &mut impl FnMut(u32, u32, bool)) {
    let w = width_of(name);
    let code = |c: u16| u32::from(c);
    match i.enc {
        Enc::Sop2 => {
            f(code(i.sdst()), w, true);
            f(code(i.ssrc0()), w, false);
            f(code(i.ssrc1()), w, false);
        }
        Enc::Sop1 => {
            // s_cmov and s_movrel read their destination too.
            f(code(i.sdst()), w, !(name.starts_with("s_cmov") || name.starts_with("s_movrel")));
            f(code(i.ssrc0()), w, false);
        }
        // SOPK: s_movk and s_getreg only write SDST; s_setreg, s_cmpk, s_addk, s_mulk, s_cmovk read it.
        Enc::Sopk => f(code(i.sdst()), w, matches!(name, "s_movk_i32" | "s_getreg_b32")),
        Enc::Sopc => {
            f(code(i.ssrc0()), w, false);
            f(code(i.ssrc1()), w, false);
        }
        Enc::Sopp => {}
        Enc::Smem => {
            f(code(i.sdst()), w, true);
            f(code(i.smem_sbase()), if name.contains("buffer") { 4 } else { 2 }, false);
            f(code(i.smem_soffset()), 1, false);
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
            f(code(i.src(0)), w, false);
            // v_readlane and v_readfirstlane write an SGPR named in the VDST field.
            if name.contains("readlane") || name.contains("readfirstlane") {
                f(code(i.vdst()), 2, true);
            }
        }
        Enc::Vop3 | Enc::Vop3p => {
            for k in 0..3 {
                f(code(i.src(k)), w, false);
            }
            if name.contains("readlane") || name.contains("readfirstlane") || name.starts_with("v_cmp") {
                f(code(i.vdst()), 2, true);
            }
            if i.is_vop3b() {
                f(code(i.vop3_sdst()), 2, true);
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            f(code(i.buf_srsrc()), 4, false);
            f(code(i.buf_soffset()), 1, false);
        }
        Enc::Mimg => {
            f(code(i.mimg_srsrc()), 8, false);
            f(code(i.mimg_ssamp()), 4, false);
        }
        Enc::Flat | Enc::Global | Enc::Scratch => f(code(i.flat_saddr()), 2, false),
        Enc::Ds | Enc::Vintrp | Enc::Exp => {}
    }
    // SDWA compares write an SGPR pair named in the extension dword.
    if let Some(s) = i.sdwa_sdst() {
        f(code(s), 2, true);
    }
}

/// The value of a scalar source operand that is a constant (an inline constant or the literal), else None (a register).
fn constant_of(i: &Inst, operand: u16) -> Option<u32> {
    match operand {
        128 => Some(0),
        129..=192 => Some(u32::from(operand) - 128),
        193..=208 => Some((-(i32::from(operand) - 192)) as u32),
        rdna::OP_LITERAL => i.lit,
        _ => None,
    }
}

/// COMPUTE_PGM_RSRC2.TG_SIZE_EN adds the thread group size word to the SGPRs (RDNA2 ISA 3.12.2): `{first_wave, 6'h00, wave_id_in_group[4:0],
/// 2'h0, ordered_append_term[11:0], threadgroup_size_in_waves[5:0]}`, bits 31, 24:20 and 5:0 the translation gives (`translate/mem.rs`
/// `tg_size_sgpr`) and bits 17:6, `ordered_append_term`, no source gives a value for (the ISA names the field and uses it for the ordered-append unit only, which
/// no translation has). So a program may take the word only through an instruction that drops those bits: `s_and_b32` with a constant that has
/// bits 17:6 clear, `s_bfe_u32` with a constant field outside 17:6, `s_lshr_b32` by 18 or more, `s_bitcmp0/1_b32` of a bit outside 17:6.
/// Returns the byte offset of the first instruction that names the word as a source in any other way (flow-insensitive: a later write of
/// the register does not make a read safe), or None.
pub fn tg_size_term_read(insts: &[Inst], rsrc2: u32) -> Option<u32> {
    let sgpr = scratch_sgpr_index(rsrc2) - 1; // the word sits just before the scratch offset: user data, group ids, then the word
    const TERM: u32 = 0x3_FFC0; // bits 17:6
    let term_free = |k: u32| k & TERM == 0;
    for i in insts {
        let name = i.base_name().unwrap_or("");
        let mut read = false;
        scalar_operands(i, name, &mut |base, width, dest| {
            if !dest && base <= sgpr && sgpr < base + width {
                read = true;
            }
        });
        if !read {
            continue;
        }
        let (a, b) = (i.ssrc0(), i.ssrc1());
        let is_s = |op: u16| u32::from(op) == sgpr;
        let ok = match (i.enc, name) {
            (Enc::Sop2, "s_and_b32") => match (is_s(a), is_s(b)) {
                (true, false) => constant_of(i, b).is_some_and(term_free),
                (false, true) => constant_of(i, a).is_some_and(term_free),
                _ => false,
            },
            (Enc::Sop2, "s_bfe_u32") => is_s(a) && !is_s(b) && constant_of(i, b).is_some_and(|c| {
                let (offset, width) = (c & 0x1F, (c >> 16) & 0x7F);
                width == 0 || offset + width <= 6 || offset > 17
            }),
            (Enc::Sop2, "s_lshr_b32") => is_s(a) && !is_s(b) && constant_of(i, b).is_some_and(|c| c & 0x1F >= 18),
            (Enc::Sopc, "s_bitcmp0_b32" | "s_bitcmp1_b32") => is_s(a) && !is_s(b) && constant_of(i, b).is_some_and(|c| !(6..=17).contains(&(c & 0x1F))),
            _ => false,
        };
        if !ok {
            return Some(i.pc);
        }
    }
    None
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
    fn a_trap_temporary_is_a_read_or_a_write_by_its_operand_field() {
        // s_mov_b32 ttmp3, s6 writes; s_mov_b32 s5, ttmp15 reads; neither names the other.
        let w = scan(&[s_mov_b32(111, 6), END], 0);
        assert!(w.ttmp_write && !w.ttmp_read && w.names_ttmp);
        let r = scan(&[s_mov_b32(5, 123), END], 0);
        assert!(r.ttmp_read && !r.ttmp_write && r.names_ttmp);
        let n = scan(&[s_mov_b32(5, 6), END], 0);
        assert!(!n.ttmp_read && !n.ttmp_write);
    }

    #[test]
    fn lane_layout_is_set_by_every_instruction_that_sees_which_lanes_share_a_wave_and_not_by_plain_code() {
        // v_mov_b32 v2, 1.0: plain. v_readfirstlane_b32 s8, v1; v_readlane_b32 s8, v1, s4 (the other forms are `rdna::cross_lane` and the name list).
        assert!(!scan(&[0x7E0402F2, END], 0).lane_layout);
        assert!(scan(&[0x7E10_0501, END], 0).lane_layout, "v_readfirstlane_b32");
        let vop3 = |name: &str| rdna::tables::VOP3.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32;
        assert!(scan(&[0xd500_0000 | vop3("v_readlane_b32_e64") << 16 | 8, 0x101 | 4 << 9, END], 0).lane_layout, "v_readlane_b32");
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

    const TG: u32 = (2 << 1) | (1 << 10); // two user SGPRs, TG_SIZE_EN: the thread group size word is s2.

    fn sop2(op: u32, dst: u32, s0: u32, s1: u32) -> u32 {
        0x8000_0000 | (op << 23) | (dst << 16) | (s1 << 8) | s0
    }

    fn sopc(op: u32, s0: u32, s1: u32) -> u32 {
        0xBF00_0000 | (op << 16) | (s1 << 8) | s0
    }

    const LITERAL: u32 = 255;
    const AND: u32 = 0xE;
    const LSHR: u32 = 0x20;
    const BFE: u32 = 0x27;
    const BITCMP1: u32 = 0xD;

    fn tg_read(words: &[u32]) -> Option<u32> {
        let insts = rdna::decode_program(words).expect("decodes");
        tg_size_term_read(&insts, TG)
    }

    #[test]
    fn the_thread_group_size_word_may_be_taken_only_through_forms_that_drop_the_append_term() {
        // Row sh-0230 (TG_SIZE_EN). Bits 17:6 are `ordered_append_term`, which no source gives a value for.
        // s_and_b32 with a constant whose bits 17:6 are clear (0x3f the wave count, 0x1f00000 the wave id, 0x80000000 the first wave).
        for mask in [0x3Fu32, 0x01F0_0000, 0x8000_0000, 0x81F0_003F, 0] {
            assert_eq!(tg_read(&[sop2(AND, 5, 2, LITERAL), mask, END]), None, "and {mask:#x}");
            assert_eq!(tg_read(&[sop2(AND, 5, LITERAL, 2), mask, END]), None, "and {mask:#x} (constant first)");
        }
        // Any constant with a bit in 17:6, including the inline constant 64 (bit 6) and the minus ones, reads the term.
        for mask in [0x40u32, 0x3_FFC0, 0x1000, 0xFFFF_FFFF, 0x20_0040] {
            assert_eq!(tg_read(&[sop2(AND, 5, 2, LITERAL), mask, END]), Some(0), "and {mask:#x}");
        }
        assert_eq!(tg_read(&[sop2(AND, 5, 2, 191), END]), None, "inline 63");
        assert_eq!(tg_read(&[sop2(AND, 5, 2, 192), END]), Some(0), "inline 64");
        assert_eq!(tg_read(&[sop2(AND, 5, 2, 193), END]), Some(0), "inline -1");
        // s_bfe_u32: offset in bits 4:0, width in bits 22:16 of the constant: fields that miss 17:6 pass.
        for (offset, width, ok) in [(0u32, 6u32, true), (20, 5, true), (31, 1, true), (18, 13, true), (0, 7, false), (5, 2, false), (6, 1, false), (17, 1, false), (12, 12, false), (4, 0, true)] {
            assert_eq!(tg_read(&[sop2(BFE, 5, 2, LITERAL), (width << 16) | offset, END]).is_none(), ok, "bfe offset {offset} width {width}");
        }
        // s_lshr_b32 by 18 or more drops the term; by less does not.
        for (shift, ok) in [(17u32, false), (18, true), (20, true), (31, true), (0, false), (6, false)] {
            assert_eq!(tg_read(&[sop2(LSHR, 5, 2, 128 + shift), END]).is_none(), ok, "lshr {shift}");
        }
        // s_bitcmp1_b32 of one bit outside 17:6.
        for (bit, ok) in [(31u32, true), (20, true), (0, true), (5, true), (6, false), (17, false), (18, true)] {
            assert_eq!(tg_read(&[sopc(BITCMP1, 2, 128 + bit), END]).is_none(), ok, "bitcmp1 {bit}");
        }
        // Any other read: a move, the word as the second operand of a shift, both operands of an and.
        assert_eq!(tg_read(&[s_mov_b32(5, 2), END]), Some(0));
        assert_eq!(tg_read(&[sop2(AND, 5, 2, 2), END]), Some(0));
        assert_eq!(tg_read(&[sop2(LSHR, 5, 7, 2), END]), Some(0));
        // A write of the register is no read, and an instruction that names neighbouring registers is none either.
        assert_eq!(tg_read(&[s_mov_b32(2, 7), END]), None);
        assert_eq!(tg_read(&[s_mov_b32(5, 3), s_mov_b32(5, 1), END]), None);
        // A program that does not name the word at all.
        assert_eq!(tg_read(&[END]), None);
    }

    #[test]
    fn plain_straight_line_code_has_no_memory_read_loop() {
        assert!(!scan(&[s_mov_b32(5, 6), END], 0).memory_read_loop);
        // s_branch to itself (offset -1): a loop with no memory read.
        assert!(!scan(&[0xBF82_FFFF, END], 0).memory_read_loop);
    }
}
