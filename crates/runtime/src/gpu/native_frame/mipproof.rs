//! A proof, once per program, of which mip levels its stores to one storage image write.
//!
//! A storage image the program writes with `image_store_mip` is bound one view per mip level from the T#'s base level
//! (`rdna::translate::BindingKind::StorageImageMips`); the store goes to the view its mip operand names, counted from the
//! base level. Which levels a dispatch wrote is what the ledger records, so the operand of every such store must be
//! proven. The proof is a walk over the decoded program in address order that follows the value of each VGPR a
//! `v_mov_b32` of a constant set, and forgets it at once at every point the walk cannot vouch for it:
//!
//! - an instruction that can write EXEC (a scalar or vector write of EXEC_LO or EXEC_HI, any `cmpx`, any lane
//!   instruction, any name with `exec`): every constant is forgotten, because a lane that is active at the store may not
//!   have been active at the move;
//! - an instruction that writes VGPRs: the eight registers from its destination, or every register for an encoding
//!   or instruction the walk has no rule for;
//! - a branch target (the code is not straight line there: another path may reach the store without the move): every
//!   constant is forgotten. A jump through a register (`s_setpc`, `s_swappc`, `s_call`) refuses the whole proof.
//!
//! The mip operand is the address VGPR after the coordinates (AMD RDNA2 ISA, MIMG: for `IMAGE_STORE_MIP` the address
//! is the coordinates then the mip level; the translator reads it the same way, `addr_vgpr` in `rdna/src/translate/mem.rs`).
//! A store whose operand is not a constant so proven, a packed (A16) address, or any other operation on the image
//! (a load, an atomic, a resource-info query) is a refusal by name: the levels it writes are not known.

use rdna::analysis::Plan;
use rdna::{Enc, Ext, Inst};
use std::collections::BTreeSet;

pub const LEVEL_UNPROVEN: &str = "storage_mips_level_unproven";
pub const OTHER_OP: &str = "storage_mips_other_op";
pub const INDIRECT_JUMP: &str = "storage_mips_indirect_jump";
pub const PACKED_ADDRESS: &str = "storage_mips_packed_address";

/// The number of address components before the mip operand of an image instruction of dimension code `dim`
/// (MIMG DIM, `rdna::translate::mem::inst_dim`: 1D, 2D, 3D, cube, 1D array, 2D array, 2D MSAA, 2D MSAA array).
fn coords(dim: u32) -> u32 {
    match dim {
        0 => 1,
        1 | 4 => 2,
        2 | 3 | 5 | 6 => 3,
        _ => 4,
    }
}

/// The address VGPR `k` of an image instruction (NSA or contiguous): `addr_vgpr` of the translator.
fn addr_vgpr(ins: &Inst, k: u32) -> u32 {
    let nsa = rdna::bits(ins.w0, 1, 2);
    if nsa == 0 || k == 0 {
        rdna::bits(ins.w1, 0, 8) + if nsa == 0 { k } else { 0 }
    } else {
        u32::from(ins.nsa[(k - 1) as usize])
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    None,
    /// VGPRs `lo..lo + 8` are written.
    Vgprs(usize),
    /// Anything may be written, EXEC included.
    All,
}

/// What an instruction may change of the state the walk follows (the VGPR constants and EXEC).
pub(super) fn effect(i: &Inst) -> Effect {
    let name = i.name().unwrap_or("");
    let exec = |reg: u16| matches!(reg, rdna::OP_EXEC_LO | rdna::OP_EXEC_HI);
    if name.is_empty() || name.contains("exec") || name.contains("lane") {
        return Effect::All;
    }
    match i.enc {
        Enc::Sopp => Effect::None,
        Enc::Sopc => Effect::None,
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
            if exec(i.sdst()) || exec(i.sdst().wrapping_add(1)) { Effect::All } else { Effect::None }
        }
        Enc::Smem => if i.sdst() >= 100 { Effect::All } else { Effect::None },
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            if name.contains("cmpx") {
                return Effect::All;
            }
            // A scalar destination of a vector instruction (a carry, a compare, a lane read): EXEC among them.
            if i.enc == Enc::Vop3 && (exec(i.vop3_sdst()) || exec(i.vop3_sdst().wrapping_add(1))) {
                return Effect::All;
            }
            if i.enc == Enc::Vop3 && name.starts_with("v_cmp") {
                return if exec(i.vdst()) || exec(i.vdst().wrapping_add(1)) { Effect::All } else { Effect::None };
            }
            if i.enc == Enc::Vopc {
                return if i.sdwa_sdst().is_some_and(|d| exec(d) || exec(d + 1)) { Effect::All } else { Effect::None };
            }
            Effect::Vgprs(i.vdst() as usize)
        }
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Ds => Effect::Vgprs(i.vdst() as usize),
        _ => Effect::All,
    }
}

/// The value a source operand holds: an inline constant or the literal.
fn constant(i: &Inst, code: u16) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some((-i32::from(code - 192)) as u32),
        rdna::OP_LITERAL => i.lit,
        _ => None,
    }
}

/// The levels, counted from the T#'s base level, that the stores of `insts` to image resource `res` of `plan` write:
/// level 0 for an `image_store`, the proven constant for an `image_store_mip`. Ascending, each once.
pub fn written_levels(insts: &[Inst], plan: &Plan, res: usize) -> Result<Vec<u32>, &'static str> {
    // The code is straight line between its branch targets.
    let mut targets: BTreeSet<u32> = BTreeSet::new();
    for i in insts {
        let name = i.name().unwrap_or("");
        if matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_call_b64" | "s_rfe_b64") {
            return Err(INDIRECT_JUMP);
        }
        if i.enc == Enc::Sopp && name.contains("branch") {
            targets.insert((i.pc as i64 + 4 + 4 * i64::from(i.simm16() as i16)) as u32);
        }
    }
    let mut consts: Vec<Option<u32>> = vec![None; 256];
    let mut levels: BTreeSet<u32> = BTreeSet::new();
    for i in insts {
        if targets.contains(&i.pc) {
            consts.iter_mut().for_each(|c| *c = None);
        }
        let name = i.name().unwrap_or("");
        if i.enc == Enc::Mimg && plan.inst_res.get(&i.pc).is_some_and(|&(r, _)| r == res) {
            match name {
                "image_store" => {
                    levels.insert(0);
                }
                "image_store_mip" => {
                    if i.mimg_a16() {
                        return Err(PACKED_ADDRESS);
                    }
                    let reg = addr_vgpr(i, coords(i.mimg_dim())) as usize;
                    let level = consts.get(reg).copied().flatten().ok_or(LEVEL_UNPROVEN)?;
                    levels.insert(level);
                }
                _ => return Err(OTHER_OP),
            }
        }
        match effect(i) {
            Effect::None => {}
            Effect::All => consts.iter_mut().for_each(|c| *c = None),
            Effect::Vgprs(lo) => (lo..(lo + 8).min(256)).for_each(|r| consts[r] = None),
        }
        if i.enc == Enc::Vop1 && name == "v_mov_b32" && i.ext == Ext::None {
            consts[i.vdst() as usize] = constant(i, i.src(0));
        }
    }
    Ok(levels.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_of(code: &[u32], user: u16) -> (Vec<Inst>, Plan) {
        let insts = rdna::decode_program(code).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, user, 0, false);
        (insts, plan)
    }

    #[test]
    fn dimensions_have_their_coordinates_before_the_mip() {
        assert_eq!([coords(0), coords(1), coords(2), coords(3), coords(4), coords(5), coords(6), coords(7)], [1, 2, 3, 3, 2, 3, 3, 4]);
    }

    /// A downsample program of the title (108 words): `image_store` to the first level of its storage image, then
    /// `image_store_mip` with the mip operand `v_mov_b32 v15, 1` and, after an EXEC write and lane permutes, `v_mov_b32 v11, 2`.
    const DOWNSAMPLE: [u32; 108] = [0xbfa00003, 0xd7460004, 0x04010602, 0xd7460005, 0x04050603, 0xf4080200, 0xfa000000, 0xbf8cc07f, 0xf4041a84, 0xfa000008, 0xf4080405, 0xfa0000b0, 0x7e000d04, 0x7e020d05, 0xf40c0004, 0xfa000020, 0xf40c0204, 0xfa000060, 0x360c0a81, 0x060000f0, 0x060202f0, 0x36100881, 0xbf8cc07f, 0x1000006a, 0x1002026b, 0xf09c0f08, 0x00800000, 0xbf8c3f70, 0xf0200f08, 0x00020004, 0x060000fa, 0xff08b100, 0x060404fa, 0xff08b102, 0x060606fa, 0xff08b103, 0x060202fa, 0xff08b101, 0x061200fa, 0xff092800, 0x060e04fa, 0xff092802, 0x061406fa, 0xff092803, 0x061602fa, 0xff092801, 0x7da40c80, 0x7da41080, 0xbf88000d, 0x2c1a0881, 0x2c1c0a81, 0x7e1e0281, 0x100012ff, 0x3e800000, 0x100614ff, 0x3e800000, 0x10040eff, 0x3e800000, 0x100216ff, 0x3e800000, 0xf0240f08, 0x0002000d, 0xbefe04c1, 0xbeea03ff, 0xfedcba98, 0x36020a83, 0x36040883, 0x060612fa, 0xff084e09, 0x060016fa, 0xff084e0b, 0x061014fa, 0xff084e0a, 0x060e0efa, 0xff084e07, 0xd778100b, 0x01a9ff03, 0x76543210, 0xd7781006, 0x01a9ff00, 0x76543210, 0xd778100a, 0x01a9ff08, 0x76543210, 0xd7781009, 0x01a9ff07, 0x76543210, 0x7da40280, 0x7da40480, 0xbf880011, 0x0602070b, 0x0604110a, 0x060e0f09, 0x060c0106, 0x2c120882, 0x2c140a82, 0x7e160282, 0x100002ff, 0x3d800000, 0x100604ff, 0x3d800000, 0x10040eff, 0x3d800000, 0x10020cff, 0x3d800000, 0xf0240f08, 0x00020009, 0xbf810000];

    fn written(code: &[u32]) -> Result<Vec<u32>, &'static str> {
        let (insts, plan) = plan_of(code, 16);
        let image = plan.resources.iter().position(|r| r.written).unwrap();
        written_levels(&insts, &plan, image)
    }

    #[test]
    fn the_levels_of_a_downsample_are_the_constants_its_mip_operands_were_moved_from() {
        assert_eq!(written(&DOWNSAMPLE), Ok(vec![0, 1, 2]));
    }

    #[test]
    fn a_mip_operand_nothing_moved_a_constant_into_is_not_proven() {
        // The move into v15 becomes an `s_nop`: the first mip store's operand is a register no constant was put in.
        let mut code = DOWNSAMPLE;
        code[0xcc / 4] = 0xBF80_0000;
        assert_eq!(written(&code), Err(LEVEL_UNPROVEN));
    }

    #[test]
    fn a_branch_target_between_the_move_and_the_store_forgets_the_constant() {
        // The `s_cbranch_execz` at 0xc0 jumps to 0xf8; make it jump to the store at 0xf0 instead (simm16 words: (0xf0 - 0xc4) / 4 = 11).
        let mut code = DOWNSAMPLE;
        assert_eq!(code[0xc0 / 4] >> 16, 0xbf88);
        code[0xc0 / 4] = (code[0xc0 / 4] & 0xffff_0000) | 11;
        assert_eq!(written(&code), Err(LEVEL_UNPROVEN));
    }

    /// proof-0129: the other refusals of the proof, each by its name (the program of the title with one word changed): an operation on the image
    /// that is not a store (`storage_mips_other_op`: here the first `image_store` made an `image_load`), a packed (A16) address on a mip store
    /// (`storage_mips_packed_address`) and a jump through a register (`storage_mips_indirect_jump`: the first word made `s_setpc_b64 s[0:1]`).
    #[test]
    fn r5_an_other_op_a_packed_address_and_an_indirect_jump_are_refused_by_name() {
        let mut other = DOWNSAMPLE;
        assert_eq!(other[28], 0xf0200f08);
        other[28] = 0xf0000f08;
        assert_eq!(written(&other), Err(OTHER_OP));
        let mut packed = DOWNSAMPLE;
        let at = packed.iter().position(|&w| w == 0xf0240f08).unwrap();
        packed[at + 1] |= 1 << 30;
        assert_eq!(written(&packed), Err(PACKED_ADDRESS));
        let mut jump = DOWNSAMPLE;
        jump[0] = 0xbe80_2000;
        assert_eq!(written(&jump), Err(INDIRECT_JUMP));
        // Must change nothing: the unchanged program still proves its levels.
        assert_eq!(written(&DOWNSAMPLE), Ok(vec![0, 1, 2]));
    }

    #[test]
    fn a_program_with_no_store_has_no_levels() {
        // s_endpgm
        let (insts, plan) = plan_of(&[0xBF81_0000], 0);
        assert_eq!(written_levels(&insts, &plan, 0), Ok(Vec::new()));
    }
}
