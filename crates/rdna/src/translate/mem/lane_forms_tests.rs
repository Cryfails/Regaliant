//! The lane forms of `ds_swizzle_b32` (rotate with a mask) and DPP16 (BC 1 with a source outside the row): the translation's lane maps
//! read back from the SPIR-V it makes, for every lane of a 32-lane subgroup, against the rule written out from its primary source.
//! No device: the SPIR-V is evaluated over the one built-in the lane maps depend on (`SubgroupLocalInvocationId`).

use super::super::tests::cs_spec;
use super::super::*;
use rspirv::dr::{Instruction, Module, Operand};
use std::collections::HashMap;

const S_ENDPGM: u32 = 0xBF81_0000;

fn load(spirv: &[u32]) -> Module {
    let mut loader = rspirv::dr::Loader::new();
    rspirv::binary::parse_words(spirv, &mut loader).unwrap();
    loader.module()
}

fn translated(words: &[u32]) -> Output {
    let mut spec = cs_spec([64, 1, 1]);
    spec.lane_identity = true;
    let code = crate::decode_program(words).unwrap();
    let plan = crate::analysis::analyze(&code, spec.user_sgprs, 0);
    translate(&code, &plan, &spec).unwrap()
}

fn id_of(i: &Instruction, k: usize) -> u32 {
    match i.operands.get(k) {
        Some(Operand::IdRef(x)) => *x,
        o => panic!("operand {k} of {:?} is {o:?}", i.class.opcode),
    }
}

/// The opcode number of `name` in the encoding whose opcode field starts at `shift` of a word with the base `base`.
fn op(base: u32, shift: u32, count: u32, name: &str) -> u32 {
    (0..count).find(|&o| crate::decode(&[base | o << shift, 0, 0], 0).is_ok_and(|i| i.name() == Some(name))).unwrap_or_else(|| panic!("{name}"))
}

/// `ds_swizzle_b32 v3, v1 offset:off` (RDNA2 ISA 12.13: ADDR 0, DATA0 v1, VDST v3) and the end of the program.
fn swizzle_program(off: u32) -> Vec<u32> {
    vec![0xD800_0000 | op(0xD800_0000, 18, 256, "ds_swizzle_b32") << 18 | (off >> 8) << 8 | (off & 0xFF), 1 << 8 | 3 << 24, S_ENDPGM]
}

/// `v_mov_b32 v3, v1 dpp16 ctrl bc` with every bank and row enabled, and the end of the program.
fn dpp_program(ctrl: u32, bc: u32, fi: u32) -> Vec<u32> {
    vec![0x7E00_0000 | 3 << 17 | op(0x7E00_0000, 9, 256, "v_mov_b32") << 9 | 250, 1 | ctrl << 8 | fi << 18 | bc << 19 | 0xF << 24 | 0xF << 28, S_ENDPGM]
}

struct Mod {
    module: Module,
}

impl Mod {
    fn new(spirv: &[u32]) -> Mod {
        Mod { module: load(spirv) }
    }

    fn instructions(&self) -> impl Iterator<Item = &Instruction> {
        self.module.types_global_values.iter().chain(self.module.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())))
    }

    fn by_id(&self) -> HashMap<u32, &Instruction> {
        self.instructions().filter_map(|i| i.result_id.map(|r| (r, i))).collect()
    }

    /// The variable decorated `SubgroupLocalInvocationId`.
    fn lane_var(&self) -> u32 {
        self.module
            .annotations
            .iter()
            .find(|i| i.class.opcode == spirv::Op::Decorate && i.operands.iter().any(|o| matches!(o, Operand::BuiltIn(spirv::BuiltIn::SubgroupLocalInvocationId))))
            .map(|i| id_of(i, 0))
            .expect("the translation reads SubgroupLocalInvocationId")
    }
}

/// The value of an integer or boolean expression over constants and the subgroup lane `lane`; None for anything else (a ballot, a
/// shuffle, a register).
fn eval(map: &HashMap<u32, &Instruction>, id: u32, lane_var: u32, lane: u32) -> Option<u32> {
    let i = map.get(&id)?;
    let sub = |k: usize| eval(map, id_of(i, k), lane_var, lane);
    use spirv::Op::*;
    Some(match i.class.opcode {
        Constant => match i.operands.first() {
            Some(Operand::LiteralBit32(v)) => *v,
            _ => return None,
        },
        ConstantTrue => 1,
        ConstantFalse => 0,
        Load => (id_of(i, 0) == lane_var).then_some(lane)?,
        ShiftRightLogical => sub(0)?.checked_shr(sub(1)?)?,
        ShiftLeftLogical => sub(0)?.checked_shl(sub(1)?)?,
        BitwiseOr => sub(0)? | sub(1)?,
        BitwiseAnd => sub(0)? & sub(1)?,
        BitwiseXor => sub(0)? ^ sub(1)?,
        IAdd => sub(0)?.wrapping_add(sub(1)?),
        ISub => sub(0)?.wrapping_sub(sub(1)?),
        IMul => sub(0)?.wrapping_mul(sub(1)?),
        Not => !sub(0)?,
        IEqual => u32::from(sub(0)? == sub(1)?),
        INotEqual => u32::from(sub(0)? != sub(1)?),
        UGreaterThanEqual => u32::from(sub(0)? >= sub(1)?),
        ULessThanEqual => u32::from(sub(0)? <= sub(1)?),
        LogicalAnd => u32::from(sub(0)? != 0 && sub(1)? != 0),
        Select => {
            if sub(0)? != 0 {
                sub(1)?
            } else {
                sub(2)?
            }
        }
        _ => return None,
    })
}

/// The lane `ds_swizzle_b32` with `off` reads for lane `i` of its half (RDNA2 ISA 12.13.1 pseudocode, written out here with the
/// `j |= i & 0x20` half kept and the 5-bit lane number wrapping): `i` is 0..32 and the half's bit is not part of it.
fn guide_lane(off: u32, i: u32) -> u32 {
    if off >= 0xE000 {
        let mask = off & 0x1F;
        let rev = (0..5).fold(0u32, |a, b| a | ((i >> b) & 1) << (4 - b));
        (rev >> mask.count_ones()) | (i & mask)
    } else if off >= 0xC000 {
        // rotate = offset[9:5]; mask = offset[4:0]; if (offset[10]) rotate = -rotate;
        // j = (i & mask) | ((i + rotate) & ~mask)
        let mask = off & 0x1F;
        let rotate = (off >> 5) & 0x1F;
        let rotate = if off & 0x400 != 0 { rotate.wrapping_neg() } else { rotate };
        ((i & mask) | (i.wrapping_add(rotate) & !mask)) & 0x1F
    } else if off & 0x8000 != 0 {
        (i & !3) | ((off >> (2 * (i & 3))) & 3)
    } else {
        ((((i & 0x1F) & (off & 0x1F)) | ((off >> 5) & 0x1F)) ^ ((off >> 10) & 0x1F)) & 0x1F
    }
}

/// The lane each of the 32 lanes of a subgroup reads for `ds_swizzle_b32 offset:off`, read back from the translation's shuffle index.
fn swizzle_lanes(off: u32) -> Vec<u32> {
    let out = translated(&swizzle_program(off));
    assert!(out.warnings.is_empty(), "{off:#x}: {:?}", out.warnings);
    let m = Mod::new(&out.spirv);
    let map = m.by_id();
    let lane_var = m.lane_var();
    let shuffles: Vec<&Instruction> = m.instructions().filter(|i| i.class.opcode == spirv::Op::GroupNonUniformShuffle).collect();
    assert!(!shuffles.is_empty(), "{off:#x}: no shuffle");
    // Every shuffle of the instruction (the value's and the lane's EXEC bit's) reads the same lane.
    let first: Vec<u32> = (0..32).map(|l| eval(&map, id_of(shuffles[0], 2), lane_var, l).unwrap_or_else(|| panic!("{off:#x}: lane map not evaluable"))).collect();
    for s in &shuffles {
        let again: Vec<u32> = (0..32).map(|l| eval(&map, id_of(s, 2), lane_var, l).unwrap()).collect();
        assert_eq!(again, first, "{off:#x}");
    }
    first
}

/// ds_swizzle_b32, rotate with a mask (RDNA2 ISA 12.13.1 pseudocode, owner G391's best-evidence choice over the guide's examples):
/// every mask 0..31, every rotation, both directions; no lane reads outside its 32 lanes.
#[test]
fn swizzle_rotate_with_a_mask_takes_the_pseudocode_for_every_lane_and_stays_in_the_half() {
    for mask in 0..32u32 {
        for rot in 0..32u32 {
            for dir in [0u32, 0x400] {
                let off = 0xC000 | dir | rot << 5 | mask;
                let lanes = swizzle_lanes(off);
                for i in 0..32u32 {
                    assert_eq!(lanes[i as usize], guide_lane(off, i), "off {off:#x} lane {i}");
                    assert!(lanes[i as usize] < 32);
                }
            }
        }
    }
    // The cases the formula is read from: rotate left 1, mask 1 gives even lane i the lane (i + 1) & ~1 ... i.e. lane 0 reads itself
    // (the pseudocode), odd lane 1 reads (1 & 1) | (2 & ~1) = 3, lane 31 reads (31 & 1) | (32 & 31 & ~1) = 1.
    let l = swizzle_lanes(0xC000 | 1 << 5 | 1);
    assert_eq!((l[0], l[1], l[2], l[31]), (0, 3, 2, 1));
    // Mask 0x1F keeps every lane; mask 0 is the plain rotation (the guide's mask 0 examples, left and right by 1).
    assert_eq!(swizzle_lanes(0xC000 | 5 << 5 | 0x1F), (0..32).collect::<Vec<_>>());
    let left = swizzle_lanes(0xC000 | 1 << 5);
    assert_eq!((left[0], left[30], left[31]), (1, 31, 0));
    let right = swizzle_lanes(0xC000 | 0x400 | 1 << 5);
    assert_eq!((right[0], right[1], right[31]), (31, 0, 30));
}

/// The other swizzle modes are unchanged (must change nothing): and/or/xor, quad and FFT keep their lane maps.
#[test]
fn swizzle_modes_other_than_rotate_with_a_mask_keep_their_lane_maps() {
    for off in [0x041F, 0x401F, 0x7C10, 0x0400 | 0x1F, 0x8000 | 0x1B, 0x8000 | 0xE4, 0xE000 | 0x10, 0xE000, 0xE000 | 0x1F, 0xE000 | 0x05, 0xC000 | 5 << 5, 0xC000 | 0x400 | 3 << 5] {
        let lanes = swizzle_lanes(off);
        for i in 0..32u32 {
            assert_eq!(lanes[i as usize], guide_lane(off, i), "off {off:#x} lane {i}");
        }
    }
}

/// DPP16 with BC 1 (LLVM AMDGPU modifier syntax, `bound_ctrl`: "Accessing data from an invalid lane will return zero."): a source
/// outside the row reads 0 and the lane writes, whatever the EXEC; BC 0 keeps the write skipped. The value is the translation's
/// `select(valid, fetched, 0)`, `valid` = (source in the row) and (source lane executing); the lane's write enable is `valid` only
/// with BC 0.
#[test]
fn dpp16_bc1_out_of_row_reads_zero_and_writes_for_every_shift() {
    for ctrl in (0x101..=0x10Fu32).chain(0x111..=0x11F) {
        for fi in [0, 1] {
            let n = ctrl & 15;
            let shl = ctrl < 0x110;
            let run = |bc: u32| {
                let out = translated(&dpp_program(ctrl, bc, fi));
                assert!(out.warnings.is_empty(), "{ctrl:#x} bc{bc} fi{fi}: {:?}", out.warnings);
                let m = Mod::new(&out.spirv);
                let map = m.by_id();
                let lane_var = m.lane_var();
                // The in-row test: the one operand of the `valid` conjunction that depends on the lane number alone.
                let valid: Vec<&Instruction> = m
                    .instructions()
                    .filter(|i| i.class.opcode == spirv::Op::LogicalAnd)
                    .filter(|i| {
                        let a = eval(&map, id_of(i, 0), lane_var, 0).is_some();
                        let b = eval(&map, id_of(i, 1), lane_var, 0).is_some();
                        a != b && m.instructions().any(|s| s.class.opcode == spirv::Op::Select && id_of(s, 0) == i.result_id.unwrap() && eval(&map, id_of(s, 2), lane_var, 0) == Some(0))
                    })
                    .collect();
                assert_eq!(valid.len(), 1, "{ctrl:#x} bc{bc} fi{fi}: the valid conjunction");
                let v = valid[0];
                let in_row = |l: u32| {
                    let side = if eval(&map, id_of(v, 0), lane_var, 0).is_some() { 0 } else { 1 };
                    eval(&map, id_of(v, side), lane_var, l).unwrap() != 0
                };
                // The value select reads 0 where the source is out of the row (cond false) whatever the fetched value is.
                let uses = m.instructions().filter(|i| i.operands.iter().any(|o| matches!(o, Operand::IdRef(x) if *x == v.result_id.unwrap()))).count();
                ((0..32).map(in_row).collect::<Vec<bool>>(), uses)
            };
            let (rows1, uses1) = run(1);
            let (rows0, uses0) = run(0);
            let want: Vec<bool> = (0..32u32).map(|l| if shl { (l & 15) + n <= 15 } else { (l & 15) >= n }).collect();
            assert_eq!(rows1, want, "{ctrl:#x} fi{fi}");
            assert_eq!(rows0, want, "{ctrl:#x} fi{fi} bc0");
            // BC 1: `valid` only picks the value (one use), the write does not depend on it; BC 0 also gates the write on it.
            assert_eq!(uses1, 1, "{ctrl:#x} fi{fi}: BC 1 write enable does not use the source's validity");
            assert!(uses0 > uses1, "{ctrl:#x} fi{fi}: BC 0 write enable uses it");
        }
    }
}
