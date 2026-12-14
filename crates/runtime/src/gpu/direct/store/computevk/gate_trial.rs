//! Private creation and binary reload timing for the exact resource gate.

use super::super::{ids_used, load_exact, run_pair};
use rspirv::{
    binary::Assemble,
    dr::{Function, Instruction as Inst, Module, Operand},
    spirv::{ExecutionModel, Op, Word},
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

#[path = "gate_trial_words.rs"]
mod words;

const FLOOR: usize = 128;

#[test]
#[ignore = "requires verified stored compute modules and a shader object device"]
fn measure_resource_gate_in_memory() {
    run_pair(candidate);
}

#[derive(Default)]
struct Alpha {
    forward: BTreeMap<Word, Word>,
    reverse: BTreeSet<Word>,
}

fn renamed_operand(a: &Operand, b: &Operand) -> Option<(Word, Word)> {
    use Operand::{IdMemorySemantics, IdRef, IdScope};
    match (a, b) {
        (IdRef(a), IdRef(b))
        | (IdScope(a), IdScope(b))
        | (IdMemorySemantics(a), IdMemorySemantics(b)) => Some((*a, *b)),
        _ => None,
    }
}

fn defs(module: &Module) -> Option<Vec<Option<&Inst>>> {
    let bound = module.header.as_ref()?.bound as usize;
    if !(1..=0x3f_ffff).contains(&bound) {
        return None;
    }
    let mut defs = vec![None; bound];
    for inst in module.all_inst_iter() {
        if let Some(id) = inst.result_id {
            if id == 0 || defs.get_mut(id as usize)?.replace(inst).is_some() {
                return None;
            }
        }
    }
    module
        .all_inst_iter()
        .flat_map(ids_used)
        .all(|id| defs.get(id as usize).is_some_and(Option::is_some))
        .then_some(defs)
}

impl Alpha {
    fn bind(&mut self, a: Word, b: Word) -> Option<()> {
        if !self.reverse.insert(b) || self.forward.insert(a, b).is_some() {
            return None;
        }
        Some(())
    }

    fn id(&mut self, a: Word, b: Word, td: &[Option<&Inst>], md: &[Option<&Inst>]) -> Option<()> {
        if let Some(&id) = self.forward.get(&a) {
            return (id == b).then_some(());
        }
        // All function and local IDs are seeded before the comparison. The
        // remaining dependencies can only be the template's exact types/constants.
        let x = td.get(a as usize).copied().flatten()?;
        let y = md.get(b as usize).copied().flatten()?;
        if !matches!(
            x.class.opcode,
            Op::TypeVoid
                | Op::TypeBool
                | Op::TypeInt
                | Op::TypePointer
                | Op::TypeFunction
                | Op::Constant
        ) {
            return None;
        }
        self.bind(a, b)?;
        self.inst(x, y, td, md)
    }

    fn inst(
        &mut self,
        a: &Inst,
        b: &Inst,
        td: &[Option<&Inst>],
        md: &[Option<&Inst>],
    ) -> Option<()> {
        if a.class.opcode != b.class.opcode || a.operands.len() != b.operands.len() {
            return None;
        }
        for (a, b) in [(a.result_type, b.result_type), (a.result_id, b.result_id)] {
            match (a, b) {
                (Some(a), Some(b)) => self.id(a, b, td, md)?,
                (None, None) => (),
                _ => return None,
            }
        }
        for (a, b) in a.operands.iter().zip(&b.operands) {
            match renamed_operand(a, b) {
                Some((a, b)) => self.id(a, b, td, md)?,
                None if a == b => (),
                _ => return None,
            }
        }
        Some(())
    }
}

fn entry(module: &Module) -> Option<Word> {
    let [entry] = &module.entry_points[..] else {
        return None;
    };
    let [
        Operand::ExecutionModel(ExecutionModel::GLCompute),
        Operand::IdRef(id),
        Operand::LiteralString(name),
        ..,
    ] = &entry.operands[..]
    else {
        return None;
    };
    (name == "main" && module.functions.last()?.def_id()? == *id).then_some(*id)
}

struct Proof {
    gate: usize,
    field: usize,
    alpha: Alpha,
    direct_calls: usize,
    field_calls: usize,
    form: usize,
}

fn removed(ordinal: usize) -> bool {
    matches!(ordinal, 10 | 22..=43 | 51 | 76..=81 | 87..=152 | 160..=161 | 163..=165)
}

fn removed_ids(gate: &Function) -> BTreeSet<Word> {
    gate.all_inst_iter()
        .enumerate()
        .filter(|(i, _)| removed(*i))
        .filter_map(|(_, inst)| inst.result_id)
        .collect()
}

fn prove(module: &Module) -> Option<Proof> {
    use Operand::{IdRef as R, LiteralBit32 as U};
    let main = entry(module)?;
    let select = |counts: &[usize]| {
        let mut matches = module
            .functions
            .iter()
            .enumerate()
            .filter(|(_, f)| counts.contains(&f.all_inst_iter().count()));
        let (index, function) = matches.next()?;
        matches.next().is_none().then_some((index, function))
    };
    let (gate_i, gate) = select(&[215])?;
    let (field_i, field) = select(&[33, 35])?;
    let form = field.all_inst_iter().count();
    let template = load_exact(if form == 33 {
        words::LOOP
    } else {
        words::UNROLL
    });
    if module.memory_model != template.memory_model {
        return None;
    }
    let td = defs(&template)?;
    let md = defs(module)?;
    let mut alpha = Alpha::default();
    for (a, b) in template.functions.iter().zip([gate, field]) {
        let a = a.all_inst_iter().filter_map(|i| i.result_id);
        let b = b.all_inst_iter().filter_map(|i| i.result_id);
        for (a, b) in a.zip(b) {
            alpha.bind(a, b)?;
        }
    }
    for (a, b) in template.functions.iter().zip([gate, field]) {
        for (a, b) in a.all_inst_iter().zip(b.all_inst_iter()) {
            alpha.inst(a, b, &td, &md)?;
        }
    }

    let gate_id = gate.def_id()?;
    let field_id = field.def_id()?;
    let cut = removed_ids(gate);
    let u32_ty = gate.parameters[4].result_type?;
    let is_helper = |id| id == gate_id || id == field_id;
    let mut literal_ids = BTreeSet::new();
    let mut literal = |id| {
        let def = md.get(id as usize).copied().flatten()?;
        let [U(value)] = def.operands[..] else {
            return None;
        };
        if def.class.opcode != Op::Constant || def.result_type != Some(u32_ty) {
            return None;
        }
        literal_ids.insert(id);
        Some(value)
    };
    let (mut direct_calls, mut field_calls, mut inner_calls) = (0, 0, 0);
    for fun in &module.functions {
        let caller = fun.def_id()?;
        for inst in fun.all_inst_iter() {
            if caller != gate_id && ids_used(inst).any(|id| cut.contains(&id)) {
                return None;
            }
            let references = ids_used(inst).filter(|&id| is_helper(id)).count();
            if references == 0 {
                continue;
            }
            let [
                R(target),
                R(seq),
                R(queue),
                R(ring),
                R(gate_base),
                R(code),
                R(addr),
                R(extra),
            ] = inst.operands[..]
            else {
                return None;
            };
            if inst.class.opcode != Op::FunctionCall || references != 1 || !is_helper(target) {
                return None;
            }
            let callee = if target == gate_id { gate } else { field };
            if inst.result_type != callee.def.as_ref()?.result_type {
                return None;
            }
            for (id, param) in [seq, queue, ring, gate_base, code, addr, extra]
                .into_iter()
                .zip(&callee.parameters)
            {
                if md.get(id as usize).copied().flatten()?.result_type != param.result_type {
                    return None;
                }
            }
            if caller == field_id && target == gate_id {
                // Already matched every operand and data edge of this exact helper.
                inner_calls += 1;
                continue;
            }
            if caller != main || literal(extra)? >= 64 {
                return None;
            }
            if target == gate_id {
                if !matches!(literal(code)?, 27 | 28) {
                    return None;
                }
                direct_calls += 1;
            } else {
                field_calls += 1;
            }
        }
    }
    if inner_calls != if form == 33 { 1 } else { 3 } {
        return None;
    }
    if module
        .global_inst_iter()
        .flat_map(ids_used)
        .any(|id| is_helper(id) || cut.contains(&id))
        || module
            .annotations
            .iter()
            .flat_map(ids_used)
            .any(|id| alpha.reverse.contains(&id) || literal_ids.contains(&id))
    {
        return None;
    }
    Some(Proof {
        gate: gate_i,
        field: field_i,
        alpha,
        direct_calls,
        field_calls,
        form,
    })
}

fn replace_gate(old: &[Word], gate_words: &[Word]) -> (Vec<Word>, usize) {
    let at = old
        .windows(gate_words.len())
        .position(|words| words == gate_words)
        .expect("exact source gate bytes missing");
    assert!(at >= 5);
    let mut new = old[..at].to_vec();
    let mut offset = 0;
    let mut ordinal = 0;
    let value = |i: usize, operand: usize| {
        let mut offset = 0;
        for _ in 0..i {
            offset += (gate_words[offset] >> 16) as usize;
        }
        gate_words[offset + operand]
    };
    let zero = value(9, 4);
    let one = value(16, 2);
    let code = value(5, 2);
    let addr = value(6, 2);
    let widened_extra = value(162, 2);
    while offset < gate_words.len() {
        let n = (gate_words[offset] >> 16) as usize;
        if !removed(ordinal) {
            let start = new.len();
            new.extend_from_slice(&gate_words[offset..offset + n]);
            let replacement = match ordinal {
                52 | 56 => Some((3, zero)),
                82 => Some((2, one)),
                190 => Some((3, addr)),
                196 => Some((2, code)),
                208 => Some((2, widened_extra)),
                _ => None,
            };
            if let Some((pos, id)) = replacement {
                new[start + pos] = id;
            }
        }
        offset += n;
        ordinal += 1;
    }
    assert_eq!(new.len() - at, 450);
    new.extend_from_slice(&old[at + gate_words.len()..]);
    (new, at)
}

fn prove_delta(original: &Module, candidate: &Module, proof: &Proof) {
    let expected = load_exact(if proof.form == 33 {
        words::LOOP_EXPECTED
    } else {
        words::UNROLL_EXPECTED
    });
    assert_eq!(original.header, candidate.header);
    assert!(original.global_inst_iter().eq(candidate.global_inst_iter()));
    assert_eq!(original.functions.len(), candidate.functions.len());
    let cut = removed_ids(&original.functions[proof.gate]);
    for (i, (old, new)) in original
        .functions
        .iter()
        .zip(&candidate.functions)
        .enumerate()
    {
        if i != proof.gate {
            assert!(old.all_inst_iter().eq(new.all_inst_iter()));
            continue;
        }
        assert_ne!(i, proof.field);
        let reference = &expected.functions[0];
        assert_eq!(
            reference.all_inst_iter().count(),
            new.all_inst_iter().count()
        );
        let mapped = |a: Option<Word>| a.map(|id| proof.alpha.forward[&id]);
        for (a, b) in reference.all_inst_iter().zip(new.all_inst_iter()) {
            assert_eq!(a.class.opcode, b.class.opcode);
            assert_eq!(mapped(a.result_type), b.result_type);
            assert_eq!(mapped(a.result_id), b.result_id);
            assert_eq!(a.operands.len(), b.operands.len());
            for (a, b) in a.operands.iter().zip(&b.operands) {
                match renamed_operand(a, b) {
                    Some((a, b)) => assert_eq!(proof.alpha.forward[&a], b),
                    None => assert_eq!(a, b),
                }
            }
            assert!(!ids_used(b).any(|id| cut.contains(&id)));
        }
    }
    assert!(defs(candidate).is_some());
}

fn candidate(old: &[Word], change: bool, key: u64) -> Vec<Word> {
    let (expected_words, expected_direct, expected_field, expected_form, expected_change) =
        match key {
            0xfdb19ce585279c0c => (19_633, 20, 18, 35, false),
            0x54ebb450a323e674 => (76_464, 0, 0, 0, false),
            0x6cfe7a9d99f906ce => (73_464, 142, 131, 33, true),
            0x6cfe9debf753013f => (107_687, 164, 160, 35, true),
            0x88b0cc7c546e0b91 => (232_721, 132, 132, 33, true),
            _ => panic!("unexpected sealed gate fixture"),
        };
    assert_eq!((old.len(), change), (expected_words, expected_change));
    let start = Instant::now();
    let original = load_exact(old);
    let proof = prove(&original);
    let observed = proof
        .as_ref()
        .map_or((0, 0, 0), |p| (p.direct_calls, p.field_calls, p.form));
    assert_eq!(observed, (expected_direct, expected_field, expected_form));
    if !change {
        let (direct, field, form) = match (key, proof) {
            (0xfdb19ce585279c0c, Some(p)) => {
                assert!(p.direct_calls + p.field_calls < FLOOR);
                (p.direct_calls, p.field_calls, p.form)
            }
            (0x54ebb450a323e674, None) => {
                assert!(entry(&original).is_some());
                assert!(
                    original
                        .functions
                        .iter()
                        .all(|f| f.all_inst_iter().count() != 215)
                );
                (0, 0, 0)
            }
            _ => panic!("unexpected gate control"),
        };
        println!(
            "GATE_DELTA {key:016x} direct={direct} field={field} form={form} removed=0 rewrite_us=0 proof_us={}",
            start.elapsed().as_micros()
        );
        return old.to_vec();
    }
    let proof = proof.expect("sealed resource gate shape or callers differ");
    assert!(proof.direct_calls + proof.field_calls >= FLOOR);
    let initial_proof_us = start.elapsed().as_micros();
    let start = Instant::now();
    let source = original.functions[proof.gate].assemble();
    assert_eq!(source.len(), 857);
    let (new, at) = replace_gate(old, &source);
    assert_eq!(old.len() - new.len(), 407);
    let rewrite_us = start.elapsed().as_micros();
    let start = Instant::now();
    let checked = load_exact(&new);
    prove_delta(&original, &checked, &proof);
    let mut reversed = checked.assemble();
    reversed.splice(at..at + 450, source);
    assert_eq!(reversed, old);
    println!(
        "GATE_DELTA {key:016x} direct={} field={} form={} removed=407 rewrite_us={rewrite_us} proof_us={}",
        proof.direct_calls,
        proof.field_calls,
        proof.form,
        initial_proof_us + start.elapsed().as_micros()
    );
    new
}
