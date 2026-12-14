//! Test-only extraction of the exact paired LOD feedback stores.
//! Device admission comes after full expansion equality on the reparsed module.

use super::{
    FixedLayout, Instruction as I, L32, L64, MemoryAccess, Module, Op, Operand, R, StorageClass,
    Word, ids_used, load_exact,
};
use rspirv::{
    binary::Assemble,
    dr::{Block, Builder, Function},
    spirv::{FunctionControl, SelectionControl},
};
use std::{collections::BTreeMap, time::Instant};

#[path = "gate_trial.rs"]
mod gate_trial;

const FLOOR: usize = 8;

fn gate(b: &mut Builder, predicate: Word) -> Word {
    let join = b.id();
    let yes = b.id();
    b.selection_merge(join, SelectionControl::NONE).unwrap();
    b.branch_conditional(predicate, yes, join, []).unwrap();
    b.begin_block(Some(yes)).unwrap();
    join
}

fn close(b: &mut Builder, join: Word) {
    b.branch(join).unwrap();
    b.begin_block(Some(join)).unwrap();
}

// Build the template from the existing types and constants. The entire typed
// template must match, including aligned access, both merges and all atomics.
fn helper(b: &mut Builder, u: Word, q: Word) -> (Word, Word) {
    let constant = |ty, value: Operand| {
        b.module_ref()
            .types_global_values
            .iter()
            .find(|i| {
                i.class.opcode == Op::Constant
                    && i.result_type == Some(ty)
                    && i.operands == [value.clone()]
            })
            .unwrap()
            .result_id
            .unwrap()
    };
    let [zero, one, five, mask, overflow] = [0, 1, 5, 31, 2304].map(|v| constant(u, L32(v)));
    let two = constant(q, L64(2));
    let bt = b.type_bool();
    let void = b.type_void();
    let ptr = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
    let types = [q, u, u, u, u];
    let signature = b.type_function(void, types);
    let function = b
        .begin_function(void, None, FunctionControl::DONT_INLINE, signature)
        .unwrap();
    let [feed, bank, count, mip, n] = types.map(|ty| b.function_parameter(ty).unwrap());
    b.begin_block(None).unwrap();
    let at = |b: &mut Builder, index| {
        let wide = b.u_convert(q, None, index).unwrap();
        let shifted = b.shift_left_logical(q, None, wide, two).unwrap();
        let address = b.i_add(q, None, feed, shifted).unwrap();
        b.convert_u_to_ptr(ptr, None, address).unwrap()
    };
    let p = at(b, bank);
    let held = b
        .load(u, None, p, Some(MemoryAccess::ALIGNED), [L32(4)])
        .unwrap();
    let finer = b.u_greater_than(bt, None, held, mip).unwrap();
    let join = gate(b, finer);
    b.atomic_u_min(u, None, p, one, zero, mip).unwrap();
    close(b, join);

    let p = at(b, count);
    let old = b.atomic_i_add(u, None, p, one, zero, n).unwrap();
    let sum = b.i_add(u, None, old, n).unwrap();
    let wrapped = b.u_less_than(bt, None, sum, old).unwrap();
    let join = gate(b, wrapped);
    let word = b.shift_right_logical(u, None, bank, five).unwrap();
    let index = b.i_add(u, None, overflow, word).unwrap();
    let p = at(b, index);
    let bit = b.bitwise_and(u, None, bank, mask).unwrap();
    let flag = b.shift_left_logical(u, None, one, bit).unwrap();
    b.atomic_or(u, None, p, one, zero, flag).unwrap();
    close(b, join);
    b.ret().unwrap();
    b.end_function().unwrap();
    (function, void)
}

fn instructions(blocks: &[Block]) -> impl Iterator<Item = &I> {
    blocks
        .iter()
        .flat_map(|b| b.label.iter().chain(&b.instructions))
}

// Includes the retained outer label, followed by 27 private results/labels.
type Names = [Word; 28];

fn names(blocks: &[Block]) -> Option<Names> {
    instructions(blocks)
        .filter_map(|i| i.result_id)
        .collect::<Vec<_>>()
        .try_into()
        .ok()
}

fn expand(f: &Function, args: &[Operand], names_out: &Names, branch: &I) -> Vec<Block> {
    let mut rename: BTreeMap<_, _> = names(&f.blocks)
        .unwrap()
        .into_iter()
        .zip(*names_out)
        .collect();
    assert_eq!(args.len(), 5);
    assert_eq!(f.parameters.len(), args.len());
    for (param, arg) in f.parameters.iter().zip(args) {
        let R(id) = *arg else {
            panic!("untyped argument")
        };
        rename.insert(param.result_id.unwrap(), id);
    }
    let mut blocks = f.blocks.clone();
    for i in blocks
        .iter_mut()
        .flat_map(|b| b.label.iter_mut().chain(&mut b.instructions))
    {
        if let Some(id) = &mut i.result_id {
            *id = rename[id];
        }
        for operand in &mut i.operands {
            if let R(id) = operand {
                if let Some(&new) = rename.get(id) {
                    *id = new;
                }
            }
        }
    }
    let end = blocks[4].instructions.last_mut().unwrap();
    assert_eq!(end.class.opcode, Op::Return);
    *end = branch.clone();
    blocks
}

struct Index {
    types: Vec<Option<Word>>,
    uses: Vec<usize>,
}

impl Index {
    fn read(module: &Module) -> Self {
        let size = module.header.as_ref().unwrap().bound as usize;
        assert!((1..=0x3f_ffff).contains(&size));
        let mut types = vec![None; size];
        let mut uses = vec![0; size];
        for i in module.all_inst_iter() {
            if let Some(id) = i.result_id {
                types[id as usize] = i.result_type;
            }
            for id in ids_used(i) {
                uses[id as usize] += 1;
            }
        }
        Self { types, uses }
    }

    fn recognize(&self, f: &Function, blocks: &[Block]) -> Option<(Names, [Operand; 5])> {
        let [a, b, c, d, e] = blocks else { return None };
        if [a, b, c, d, e].map(|x| x.instructions.len()) != [8, 2, 9, 10, 1]
            || b.instructions[0].class.opcode != Op::AtomicUMin
            || e.instructions[0].class.opcode != Op::Branch
        {
            return None;
        }
        let arg = |i: &I, pos: usize| match *i.operands.get(pos)? {
            R(id) => Some(id),
            _ => None,
        };
        let actual = [
            arg(&a.instructions[2], 0)?,
            arg(&a.instructions[0], 0)?,
            arg(&c.instructions[0], 0)?,
            arg(&a.instructions[5], 1)?,
            arg(&c.instructions[4], 3)?,
        ];
        let local = names(blocks)?;
        for (id, param) in actual.into_iter().zip(&f.parameters) {
            if self.types[id as usize] != param.result_type || local.contains(&id) {
                return None;
            }
        }
        let args = actual.map(R);
        let expected = expand(f, &args, &local, &e.instructions[0]);
        if !instructions(&expected).eq(instructions(blocks)) {
            return None;
        }

        // No uses in decorations, OpPhi, other blocks, other functions, etc.
        let mut inside = BTreeMap::new();
        for id in instructions(blocks).flat_map(ids_used) {
            *inside.entry(id).or_insert(0usize) += 1;
        }
        if local[1..]
            .iter()
            .any(|&id| self.uses[id as usize] != inside.get(&id).copied().unwrap_or(0))
        {
            return None;
        }
        Some((local, args))
    }
}

// Expand calls using the *reparsed* function and call arguments. Remove only the
// type, helper and fresh bound. All unaffected bytes must survive this round trip.
fn prove(old: &[Word], new: &[Word], sites: &BTreeMap<Word, Names>) {
    let mut m = load_exact(new);
    let mut entry = m.functions.pop().unwrap();
    let f = m.functions.pop().unwrap();
    let signature = m.types_global_values.pop().unwrap();
    assert_eq!(signature.class.opcode, Op::TypeFunction);
    let def = f.def.as_ref().unwrap();
    let void = def.result_type.unwrap();
    assert_eq!(
        def.operands,
        [
            Operand::FunctionControl(FunctionControl::DONT_INLINE),
            R(signature.result_id.unwrap())
        ]
    );
    let mut expected = vec![R(void)];
    expected.extend(f.parameters.iter().map(|p| R(p.result_type.unwrap())));
    assert_eq!(signature.operands, expected);
    let mut blocks = Vec::new();
    let mut expanded = 0;
    for block in entry.blocks {
        if let Some(local) = sites.get(&block.label_id().unwrap()) {
            let [call, exit] = block.instructions.as_slice() else {
                panic!("not a single call")
            };
            assert_eq!(call.class.opcode, Op::FunctionCall);
            assert_eq!(call.result_type, Some(void));
            assert_eq!(call.operands[0], R(f.def_id().unwrap()));
            assert_eq!(exit.class.opcode, Op::Branch);
            blocks.extend(expand(&f, &call.operands[1..], local, exit));
            expanded += 1;
        } else {
            blocks.push(block);
        }
    }
    assert_eq!(expanded, sites.len());
    entry.blocks = blocks;
    m.functions.push(entry);
    m.header.as_mut().unwrap().bound = old[3];
    assert!(
        m.assemble() == old,
        "LOD expansion differed from the sealed module"
    );
}

pub(super) fn candidate(old: &[Word], change: bool, key: u64) -> Vec<Word> {
    let original = load_exact(old);
    let layout = FixedLayout::read(&original);
    let start = Instant::now();
    let calls = original
        .functions
        .last()
        .unwrap()
        .all_inst_iter()
        .filter(|i| i.class.opcode == Op::GroupNonUniformUMin)
        .count()
        * 2;
    if calls < FLOOR {
        assert!(!change && calls == 0, "expected eligible LOD module");
        println!("LOD_DELTA {key:016x} tails=0 rewrite_us=0 proof_us=0");
        return old.to_vec();
    }
    assert!(change, "unexpected LOD control");
    let index = Index::read(&original);
    let mut m = original.clone();
    let mut entry = m.functions.pop().unwrap();
    let mut b = Builder::new_from_module(m);
    let (function, void) = helper(&mut b, layout.uint, layout.wide);
    assert_eq!(
        b.module_ref().types_global_values.len(),
        original.types_global_values.len() + 1
    );
    assert_eq!(
        b.module_ref()
            .types_global_values
            .last()
            .unwrap()
            .class
            .opcode,
        Op::TypeFunction
    );
    let mut sites = BTreeMap::new();
    let mut remaining = entry.blocks.into_iter();
    let mut blocks = Vec::new();
    while !remaining.as_slice().is_empty() {
        let found = remaining
            .as_slice()
            .get(..5)
            .and_then(|tail| index.recognize(b.module_ref().functions.last().unwrap(), tail));
        let mut block = remaining.next().unwrap();
        if let Some((local, args)) = found {
            assert!(sites.insert(local[0], local).is_none());
            let exit = remaining.nth(3).unwrap().instructions.pop().unwrap();
            let mut operands = vec![R(function)];
            operands.extend(args);
            let call = I::new(Op::FunctionCall, Some(void), Some(b.id()), operands);
            block.instructions = vec![call, exit];
        }
        blocks.push(block);
    }
    assert_eq!(sites.len(), calls, "incomplete or ambiguous LOD coverage");
    entry.blocks = blocks;
    let mut m = b.module();
    m.functions.push(entry);
    let bound = m.header.as_ref().unwrap().bound;
    assert_eq!(bound as usize, old[3] as usize + 35 + calls);
    assert!(bound <= 0x3f_ffff);
    let new = m.assemble();
    let rewrite_us = start.elapsed().as_micros();
    assert_eq!(old.len() - new.len(), 133 * calls - 174);
    let proof = Instant::now();
    prove(old, &new, &sites);
    println!(
        "LOD_DELTA {key:016x} tails={calls} rewrite_us={rewrite_us} proof_us={}",
        proof.elapsed().as_micros()
    );
    new
}

// Tiny CPU-only IR controls. Use one as both a call argument and the immutable
// device scope/bit seed. The second call uses another count.
#[test]
fn lod_match_requires_closed_exact_guards() {
    let mut b = Builder::new();
    let u = b.type_int(32, 0);
    let q = b.type_int(64, 0);
    let [_, one, five, mask, offset] = [0, 1, 5, 31, 2304].map(|v| b.constant_bit32(u, v));
    let feed = b.constant_bit64(q, 2);
    helper(&mut b, u, q);
    let mut m = b.module();
    let f = m.functions.pop().unwrap();
    let local = names(&f.blocks).unwrap();
    let exit = I::new(Op::Branch, None, None, vec![R(local[0])]);
    for n in [one, five] {
        let args = [feed, mask, offset, five, n].map(R);
        let mut tail = f.clone();
        tail.blocks = expand(&f, &args, &local, &exit);
        m.functions.push(tail);
        let index = Index::read(&m);
        let mut tail = m.functions.pop().unwrap();
        assert_eq!(index.recognize(&f, &tail.blocks).unwrap().1, args);
        let mut bad = tail.blocks.clone();
        bad[0].instructions[7].operands.swap(1, 2);
        assert!(index.recognize(&f, &bad).is_none());
        let mut bad = tail.blocks.clone();
        bad[2].instructions[4].operands[2] = Operand::IdMemorySemantics(one);
        assert!(index.recognize(&f, &bad).is_none());
        let escaped = tail.blocks[2].instructions[4].result_id.unwrap();
        tail.blocks.push(Block {
            label: None,
            instructions: vec![I::new(Op::IAdd, Some(u), None, vec![R(escaped), R(one)])],
        });
        m.functions.push(tail);
        assert!(
            Index::read(&m)
                .recognize(&f, &m.functions.last().unwrap().blocks[..5])
                .is_none()
        );
        m.functions.pop();
    }
}
