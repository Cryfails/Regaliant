//! Private compute trial. Run after rolling. Fold only the two instructions
//! that turn a constant command dword into its byte offset. No load, pointer,
//! add result, label or guard moves. The old shift id supplies the first
//! constant of each value, so no allocation of module ids is necessary.

use O::IdRef as R;
use rspirv::dr::{Instruction as I, Module, Operand as O};
use rspirv::spirv::{MemoryAccess, Op, StorageClass, Word};
use std::collections::{BTreeMap, BTreeSet};

const MIN_READS: usize = 256;

pub(super) fn compute(m: &mut Module, entry: Word, base: Word, uint: Word, wide: Word) {
    let Some(bound) = m.header.as_ref().map(|h| h.bound as usize) else {
        return;
    };
    if !(5 * MIN_READS..=0x3f_ffff).contains(&bound) {
        return;
    }
    let Some(f) = m.functions.last().filter(|f| f.def_id() == Some(entry)) else {
        return;
    };
    let mut words = BTreeMap::new();
    let mut two = BTreeSet::new();
    let mut pointers = BTreeSet::new();
    for i in &m.types_global_values {
        let Some(id) = i.result_id else { continue };
        match (i.class.opcode, i.result_type, i.operands.as_slice()) {
            (Op::Constant, Some(t), [O::LiteralBit32(n)]) if t == uint => {
                words.insert(id, *n);
            }
            (Op::Constant, Some(t), [O::LiteralBit64(2)]) if t == wide => {
                two.insert(id);
            }
            (Op::TypePointer, _, [O::StorageClass(StorageClass::PhysicalStorageBuffer), R(t)]) if *t == uint => {
                pointers.insert(id);
            }
            _ => {}
        }
    }
    // Exclude even annotated constants. Every other reference to a removed
    // instruction (including any decoration) makes the pair ineligible below.
    for i in &m.annotations {
        for o in &i.operands {
            if let R(id) = o {
                words.remove(id);
                two.remove(id);
            }
        }
    }
    let mut pairs = Vec::new();
    for (bi, block) in f.blocks.iter().enumerate() {
        for (at, window) in block.instructions.windows(5).enumerate() {
            let [c, s, a, p, l] = window else { continue };
            if c.class.opcode != Op::UConvert {
                continue;
            }
            let (Some(cv), Some(sh), Some(addr), Some(ptr), Some(pt)) =
                (c.result_id, s.result_id, a.result_id, p.result_id, p.result_type)
            else {
                continue;
            };
            let [R(index)] = c.operands.as_slice() else { continue };
            let Some(&n) = words.get(index) else { continue };
            let [R(from), R(bits)] = s.operands.as_slice() else {
                continue;
            };
            if c.result_type == Some(wide)
                && s.class.opcode == Op::ShiftLeftLogical
                && s.result_type == Some(wide)
                && *from == cv
                && two.contains(bits)
                && a.class.opcode == Op::IAdd
                && a.result_type == Some(wide)
                && a.operands == [R(base), R(sh)]
                && p.class.opcode == Op::ConvertUToPtr
                && pointers.contains(&pt)
                && p.operands == [R(addr)]
                && l.class.opcode == Op::Load
                && l.result_type == Some(uint)
                && l.operands == [R(ptr), O::MemoryAccess(MemoryAccess::ALIGNED), O::LiteralBit32(4)]
            {
                pairs.push((bi, at, cv, sh, u64::from(n) << 2));
            }
        }
    }
    if pairs.len() < MIN_READS {
        return;
    }
    let mut uses = vec![0u8; bound];
    for i in m.all_inst_iter() {
        for o in &i.operands {
            if let R(id) | O::IdScope(id) | O::IdMemorySemantics(id) = o {
                let Some(v) = uses.get_mut(*id as usize) else { return };
                *v = v.saturating_add(1);
            }
        }
    }
    pairs.retain(|&(_, _, c, s, _)| uses.get(c as usize) == Some(&1) && uses.get(s as usize) == Some(&1));
    if pairs.len() < MIN_READS {
        return;
    }
    let mut constants = BTreeMap::new();
    for &(_, _, _, sh, value) in &pairs {
        constants.entry(value).or_insert(sh);
    }
    if constants.len() * 2 > pairs.len() {
        return;
    }
    for (&value, &id) in &constants {
        m.types_global_values
            .push(I::new(Op::Constant, Some(wide), Some(id), vec![O::LiteralBit64(value)]));
    }
    let f = m.functions.last_mut().unwrap();
    uses.fill(0);
    for (bi, at, cv, sh, value) in pairs {
        f.blocks[bi].instructions[at + 2].operands[1] = R(constants[&value]);
        // These two ids have no other users. Mark them for a single linear
        // compaction per block without shifting any remaining pair indices.
        uses[cv as usize] = 1;
        uses[sh as usize] = 1;
    }
    for b in &mut f.blocks {
        b.instructions
            .retain(|i| !i.result_id.is_some_and(|id| uses.get(id as usize) == Some(&1)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{binary::Assemble, dr::Builder, spirv::FunctionControl};

    #[test]
    fn fixed_offsets_preserve_loads_and_large_indices() {
        // Synthetic IR only. The final read has a dynamic index. One other
        // shift escapes, so its original pair must survive too.
        let mut b = Builder::new();
        let void = b.type_void();
        let ft = b.type_function(void, []);
        let uint = b.type_int(32, 0);
        let wide = b.type_int(64, 0);
        let pt = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, uint);
        let base = b.constant_bit64(wide, 1024);
        let two = b.constant_bit64(wide, 2);
        let index = b.constant_bit32(uint, u32::MAX);
        let entry = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
        b.begin_block(None).unwrap();
        let mut previous = index;
        let mut loads = Vec::new();
        for k in 0..MIN_READS + 2 {
            let source = if k == MIN_READS + 1 { previous } else { index };
            let c = b.u_convert(wide, None, source).unwrap();
            let s = b.shift_left_logical(wide, None, c, two).unwrap();
            let a = b.i_add(wide, None, base, s).unwrap();
            let p = b.convert_u_to_ptr(pt, None, a).unwrap();
            previous = b
                .load(uint, None, p, Some(MemoryAccess::ALIGNED), [O::LiteralBit32(4)])
                .unwrap();
            loads.push(previous);
            if k == MIN_READS {
                b.i_add(wide, None, s, s).unwrap();
            }
        }
        b.ret().unwrap();
        b.end_function().unwrap();
        let mut m = b.module();
        let before = m.assemble();
        compute(&mut m, entry, two, uint, wide);
        assert_eq!(before, m.assemble(), "wrong base");
        compute(&mut m, entry, base, uint, wide);
        let after = m.assemble();
        assert_eq!(before.len() - after.len(), 9 * MIN_READS - 5);
        assert_eq!(before[3], after[3]);
        let ins = &m.functions.last().unwrap().blocks[0].instructions;
        assert_eq!(
            ins.iter()
                .filter(|i| i.class.opcode == Op::Load)
                .map(|i| i.result_id.unwrap())
                .collect::<Vec<_>>(),
            loads
        );
        assert_eq!(ins.iter().filter(|i| i.class.opcode == Op::UConvert).count(), 2);
        let folded = m.types_global_values.last().unwrap();
        assert_eq!(folded.operands, [O::LiteralBit64(0x3_ffff_fffc)]);
        for i in 0..MIN_READS {
            assert_eq!(ins[i * 3].operands, [R(base), R(folded.result_id.unwrap())]);
        }
        compute(&mut m, entry, base, uint, wide);
        assert_eq!(after, m.assemble(), "small remainder");
    }
}
