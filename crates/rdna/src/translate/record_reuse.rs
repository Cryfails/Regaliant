//! Local to one native compute entry point. The executor binds SgprData
//! to its own ring, patches it before dispatch and waits before recycling
//! its slots (exec.rs: copy_rec_loads, ring_alloc). Guest buffer addresses
//! target the separate mirror (place_one). NonWritable alone would not
//! rule out aliases through physical pointers.
//!
//! First delay independent buffer preloads, never duplicating them.
//! Then reuse definitions available on every path in the new order.

use crate::HashMap;
use Operand::{IdRef, LiteralBit32};
use rspirv::dr::{Block, Instruction, Module, Operand};
use rspirv::spirv::{Decoration, Op, Word};

/// A bad or unexpectedly large graph costs us the optimization only.
/// The builder allocates dense IDs. Bound temporary space per translation
/// and bound the fixed point work even for irreducible control flow.
const MAX_IDS: usize = 1 << 20;
const MAX_BLOCKS: usize = 1 << 16;

struct Tree {
    children: Vec<Vec<usize>>,
    parent: Vec<usize>,
    rank: Vec<usize>,
    cyclic: Vec<bool>,
}

fn dominators(blocks: &[Block]) -> Option<Tree> {
    let n = blocks.len();
    if n == 0 || n > MAX_BLOCKS {
        return None;
    }
    let mut labels = HashMap::default();
    for (b, block) in blocks.iter().enumerate() {
        if labels.insert(block.label_id()?, b).is_some() {
            return None;
        }
    }
    let mut pred = vec![Vec::new(); n];
    let mut succ = vec![Vec::new(); n];
    let mut edges = 0;
    for (b, block) in blocks.iter().enumerate() {
        let mut edge = |id: &Word| {
            let to = *labels.get(id)?;
            edges += 1;
            if to == 0 || edges > MAX_IDS {
                return None;
            }
            succ[b].push(to);
            pred[to].push(b);
            Some(())
        };
        let term = block.instructions.last()?;
        match (term.class.opcode, term.operands.as_slice()) {
            (Op::Return | Op::Unreachable, []) => {}
            (Op::Branch, [IdRef(to)]) => edge(to)?,
            (Op::BranchConditional, [IdRef(_), IdRef(t), IdRef(f)])
            | (Op::BranchConditional, [IdRef(_), IdRef(t), IdRef(f), LiteralBit32(_), LiteralBit32(_)]) => {
                edge(t)?;
                edge(f)?;
            }
            (Op::Switch, [IdRef(_), IdRef(default), cases @ ..]) => {
                edge(default)?;
                for pair in cases.chunks(2) {
                    let [LiteralBit32(_), IdRef(to)] = pair else { return None };
                    edge(to)?;
                }
            }
            _ => return None,
        }
    }

    // Iterative DFS, including back edges. Unreachable predecessors
    // never acquire a dominator and cannot contribute a definition.
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&(b, i)) = stack.last() {
        if let Some(&to) = succ[b].get(i) {
            stack.last_mut()?.1 += 1;
            if !seen[to] {
                seen[to] = true;
                stack.push((to, 0));
            }
        } else {
            order.push(b);
            stack.pop();
        }
    }
    order.reverse();
    let mut rank = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        rank[b] = i;
    }
    // Intersect known predecessor chains in reverse postorder until stable.
    let mut budget = 64 * (n + edges);
    let mut parent = vec![usize::MAX; n];
    parent[0] = 0;
    loop {
        let mut changed = false;
        for &b in &order[1..] {
            let mut known = pred[b].iter().copied().filter(|&p| parent[p] != usize::MAX);
            let mut a = known.next()?;
            budget = budget.checked_sub(pred[b].len())?;
            for mut p in known {
                while a != p {
                    budget = budget.checked_sub(1)?;
                    if rank[a] > rank[p] {
                        a = parent[a];
                    } else {
                        p = parent[p];
                    }
                }
            }
            if parent[b] != a {
                parent[b] = a;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut children = vec![Vec::new(); n];
    for &b in &order[1..] {
        children[parent[b]].push(b);
    }
    // Every cycle through b has an edge from >= b to <= b in block
    // order. Cover those intervals conservatively, including self loops.
    let mut through = vec![0; n];
    for (from, targets) in succ.iter().enumerate() {
        for &to in targets {
            if to <= from {
                through[to] = through[to].max(from);
            }
        }
    }
    let mut end = 0;
    let cyclic = through.into_iter().enumerate().map(|(b, last)| {
        end = end.max(last);
        b <= end
    }).collect();
    Some(Tree { children, parent, rank, cyclic })
}

fn id_ref(op: &Operand) -> Option<Word> {
    match op {
        IdRef(id) | Operand::IdScope(id) | Operand::IdMemorySemantics(id) => Some(*id),
        _ => None,
    }
}

#[derive(Clone, Copy, Default)]
struct Value {
    uses: u32,
    pinned: bool,
    address_type: bool,
    from_record: bool,
    remove: bool,
    replacement: Word,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Field(Word),
    // Zero pads unused slots. It is never a SPIR-V ID.
    Integer(Op, Word, [Word; 3]),
}

struct Pass {
    record: Word,
    base: Option<Word>,
    uint: Word,
    constants: HashMap<Word, Word>,
    values: Vec<Value>,
}

impl Pass {
    fn new(module: &Module, record: Word, base: Option<Word>, uint: Word) -> Option<Self> {
        let bound = module.header.as_ref()?.bound as usize;
        if bound > MAX_IDS || record as usize >= bound {
            return None;
        }
        let mut values = vec![Value::default(); bound];
        let mut constants = HashMap::default();
        // Preserve named and decorated results, including NonUniform.
        // A volatile member or a decoration group could affect the entire
        // path to a load. The translator normally emits neither.
        let mut readonly = false;
        for i in &module.annotations {
            if !matches!(i.class.opcode, Op::Decorate | Op::MemberDecorate)
                || i.operands.iter().any(|o| {
                    matches!(
                        o,
                        Operand::Decoration(Decoration::Volatile | Decoration::Coherent | Decoration::Aliased)
                    )
                })
            {
                return None;
            }
            if let [IdRef(var), Operand::Decoration(d), ..] = i.operands.as_slice() {
                if *var == record {
                    match d {
                        Decoration::NonWritable => readonly = true,
                        Decoration::DescriptorSet | Decoration::Binding => {}
                        _ => return None,
                    }
                }
            }
        }
        if !readonly {
            return None;
        }
        for i in module.global_inst_iter() {
            for id in i.operands.iter().filter_map(id_ref) {
                values.get_mut(id as usize)?.pinned = true;
            }
            if i.class.opcode == Op::Constant && i.result_type == Some(uint) {
                if let [LiteralBit32(k)] = i.operands.as_slice() {
                    constants.insert(i.result_id?, *k);
                }
            }
            if let Some(id) = i.result_id {
                let v = values.get_mut(id as usize)?;
                match (i.class.opcode, i.operands.as_slice()) {
                    (Op::TypeBool, []) | (Op::TypeInt, [LiteralBit32(32 | 64), LiteralBit32(0)]) => v.address_type = true,
                    // mem::u64_of constructs uint2 and bitcasts to ulong.
                    (Op::TypeVector, [IdRef(t), LiteralBit32(2)]) if *t == uint => v.address_type = true,
                    (Op::Undef, _) => v.pinned = true,
                    _ => {}
                }
            }
        }
        for f in &module.functions {
            for i in f.all_inst_iter() {
                if let Some(id) = i.result_id {
                    values.get(id as usize)?;
                }
                for id in i.operands.iter().filter_map(id_ref) {
                    let v = values.get_mut(id as usize)?;
                    v.uses = v.uses.checked_add(1)?;
                }
            }
        }
        // Prove *every* use of the variable is a direct chain used
        // exclusively by the next load. This includes dynamic chains,
        // unreachable code and helpers. A store, atomic, escape or other
        // unexpected pointer use anywhere invalidates the whole plan.
        let mut chains = 0;
        for block in module.functions.iter().flat_map(|f| &f.blocks) {
            for pair in block.instructions.windows(2) {
                let (ptr, load) = (&pair[0], &pair[1]);
                if ptr.class.opcode == Op::AccessChain && ptr.operands.first() == Some(&IdRef(record)) {
                    let id = ptr.result_id?;
                    if values[id as usize].uses != 1 || load.class.opcode != Op::Load || load.operands.first() != Some(&IdRef(id))
                    {
                        return None;
                    }
                    chains += 1;
                }
            }
        }
        if chains != values[record as usize].uses || chains == 0 {
            return None;
        }
        Some(Self {
            record,
            base,
            uint,
            constants,
            values,
        })
    }

    /// Only sgpr_data's plain uint load of member zero, with no memory
    /// operands. The function, variable, type and selected base (including
    /// BATCH_SINGLE) are fixed for this table. Never match the batch lookup
    /// itself, a table index, a dependent offset or a different base.
    fn field(&self, before: &[Instruction], load: &Instruction) -> Option<Word> {
        if load.class.opcode != Op::Load || load.result_type != Some(self.uint) {
            return None;
        }
        let [IdRef(p)] = load.operands.as_slice() else { return None };
        let (ptr, prev) = before.split_last()?;
        if ptr.class.opcode != Op::AccessChain || ptr.result_id != Some(*p) || self.values[*p as usize].pinned {
            return None;
        }
        let [IdRef(var), IdRef(zero), IdRef(index)] = ptr.operands.as_slice() else {
            return None;
        };
        if *var != self.record || self.constants.get(zero) != Some(&0) || self.values[*index as usize].pinned {
            return None;
        }
        let Some(base) = self.base else {
            return self.constants.get(index).copied();
        };
        let add = prev.last()?;
        if add.class.opcode != Op::IAdd || add.result_type != Some(self.uint) || add.result_id != Some(*index) {
            return None;
        }
        let [IdRef(b), IdRef(k)] = add.operands.as_slice() else {
            return None;
        };
        if *b != base || self.values[*b as usize].pinned {
            return None;
        }
        self.constants.get(k).copied()
    }

    /// mem::preload_addresses emits three separate fields, then joins
    /// low and high into a u64. Only move the complete, private sequence.
    /// A field can be relative to the command base or a direct index.
    fn preload(&self, group: &[Instruction], range: Word) -> Option<()> {
        let stride = if self.base.is_some() { 3 } else { 2 };
        let mut words = [0; 3];
        for (j, field) in group[..3 * stride].chunks_exact(stride).enumerate() {
            let (load, before) = field.split_last()?;
            self.field(before, load)?;
            words[j] = load.result_id?;
        }
        let [pair, base] = &group[3 * stride..] else { return None };
        if words[2] != range || pair.class.opcode != Op::CompositeConstruct
            || pair.operands != [IdRef(words[0]), IdRef(words[1])]
            || base.class.opcode != Op::Bitcast || base.operands != [IdRef(pair.result_id?)]
        {
            return None;
        }
        for i in group {
            let id = i.result_id?;
            let v = &self.values[id as usize];
            if v.pinned || (id != range && Some(id) != base.result_id && v.uses != 1) {
                return None;
            }
        }
        Some(())
    }

    /// Start each prefetch at the nearest non-repeating block strictly
    /// dominating all consumers. Keep one block of lead time even for
    /// single-use resources. Never move the zero page, page table, guest
    /// loads or dynamically indexed data. Plan before changing any block.
    fn delay_preloads(&self, blocks: &mut [Block], tree: &Tree, addresses: &HashMap<usize, (Word, Word)>) -> Option<()> {
        if addresses.is_empty() || blocks.len() < 3 {
            return None;
        }
        let entry = &blocks[0].instructions;
        let ranges: HashMap<_, _> = addresses.values().copied().collect();
        let len = if self.base.is_some() { 11 } else { 8 };
        let mut group_of = vec![usize::MAX; self.values.len()];
        let mut moves = Vec::new();
        for (end, i) in entry.iter().enumerate() {
            let Some(base) = i.result_id else { continue };
            let Some(&range) = ranges.get(&base) else { continue };
            let start = (end + 1).checked_sub(len)?;
            self.preload(&entry[start..=end], range)?;
            group_of[base as usize] = moves.len();
            group_of[range as usize] = moves.len();
            moves.push((start, None));
        }
        if moves.is_empty() {
            return None;
        }
        let mut budget = 64 * (blocks.len() + moves.len());
        for (b, block) in blocks.iter().enumerate() {
            for i in &block.instructions {
                for id in i.operands.iter().filter_map(id_ref) {
                    let Some((_, dest)) = moves.get_mut(group_of[id as usize]) else { continue };
                    if tree.rank[b] == usize::MAX || i.class.opcode == Op::Phi {
                        *dest = Some(0);
                        continue;
                    }
                    let mut at = tree.parent[b];
                    if let Some(mut prev) = *dest {
                        while at != prev {
                            budget = budget.checked_sub(1)?;
                            if tree.rank[at] > tree.rank[prev] {
                                at = tree.parent[at];
                            } else {
                                prev = tree.parent[prev];
                            }
                        }
                    }
                    *dest = Some(at);
                }
            }
        }
        let mut pending = HashMap::default();
        for (start, dest) in moves {
            let Some(mut at) = dest else { continue };
            while at != 0 && tree.cyclic[at] {
                budget = budget.checked_sub(1)?;
                at = tree.parent[at];
            }
            if at != 0 {
                pending.insert(start, at);
            }
        }
        if pending.is_empty() {
            return None;
        }
        // A single pass over the entry, preserving original group order
        // at each destination. Never separate a merge from its branch.
        let mut placed: HashMap<usize, Vec<Instruction>> = HashMap::default();
        let entry = &mut blocks[0].instructions;
        let mut old = std::mem::take(entry).into_iter().enumerate();
        while let Some((j, inst)) = old.next() {
            if let Some(&b) = pending.get(&j) {
                let dst = placed.entry(b).or_default();
                dst.push(inst);
                dst.extend(old.by_ref().take(len - 1).map(|(_, i)| i));
            } else {
                entry.push(inst);
            }
        }
        for (b, group) in placed {
            let body = &mut blocks[b].instructions;
            let at = body.iter().take_while(|i| i.class.opcode == Op::Phi).count();
            body.splice(at..at, group);
        }
        Some(())
    }

    /// Exact common subexpressions only. These forms have no literal,
    /// memory or flag operands. Decorations pin a result before it can
    /// enter this table. Never fold or reorder arithmetic, infer an index
    /// from a register number, or merge pointer conversions or guest loads.
    fn integer(&self, i: &Instruction) -> Option<Key> {
        let op = i.class.opcode;
        let arity = match op {
            Op::UConvert | Op::Bitcast | Op::LogicalNot => 1,
            Op::CompositeConstruct
            | Op::IAdd
            | Op::ISub
            | Op::IMul
            | Op::ShiftRightLogical
            | Op::ShiftLeftLogical
            | Op::BitwiseAnd
            | Op::BitwiseOr
            | Op::BitwiseXor
            | Op::IEqual
            | Op::INotEqual
            | Op::ULessThan
            | Op::ULessThanEqual
            | Op::UGreaterThan
            | Op::UGreaterThanEqual
            | Op::LogicalAnd
            | Op::LogicalOr => 2,
            Op::Select => 3,
            _ => return None,
        };
        let ty = i.result_type?;
        if !self.values.get(ty as usize)?.address_type || i.operands.len() != arity {
            return None;
        }
        let mut inputs = [0; 3];
        let mut rooted = false;
        for (dst, operand) in inputs.iter_mut().zip(&i.operands) {
            let IdRef(id) = operand else { return None };
            let v = &self.values[*id as usize];
            if v.pinned {
                return None;
            }
            rooted |= v.from_record;
            *dst = if v.replacement != 0 { v.replacement } else { *id };
        }
        rooted.then_some(Key::Integer(op, ty, inputs))
    }

    fn plan(&mut self, blocks: &[Block], children: &[Vec<usize>]) -> bool {
        let mut available = HashMap::default();
        let mut added = Vec::new();
        let mut stack = vec![(0usize, None)];
        let mut changed = false;
        while let Some((b, exit)) = stack.pop() {
            if let Some(start) = exit {
                for key in added.drain(start..) {
                    available.remove(&key);
                }
                continue;
            }
            stack.push((b, Some(added.len())));
            stack.extend(children[b].iter().map(|&child| (child, None)));
            let insts = &blocks[b].instructions;
            for (at, i) in insts.iter().enumerate() {
                let Some(id) = i.result_id else { continue };
                if self.values[id as usize].pinned {
                    continue;
                }
                let key = if i.class.opcode == Op::Load {
                    self.field(&insts[..at], i).map(Key::Field)
                } else {
                    self.integer(i)
                };
                let Some(key) = key else { continue };
                self.values[id as usize].from_record = true;
                if let Some(&first) = available.get(&key) {
                    self.values[id as usize].replacement = first;
                    self.values[id as usize].remove = true;
                    changed = true;
                    if !matches!(key, Key::Field(_)) {
                        continue;
                    }
                    // The pointer has one use by construction. Remove its
                    // private index add only if it too dies with this load.
                    let ptr = insts[at - 1].result_id.unwrap();
                    self.values[ptr as usize].remove = true;
                    if self.base.is_some() {
                        let index = insts[at - 2].result_id.unwrap();
                        let v = &mut self.values[index as usize];
                        v.remove = v.uses == 1;
                    }
                } else {
                    available.insert(key, id);
                    added.push(key);
                }
            }
        }
        changed
    }

    fn apply(&self, blocks: &mut [Block]) {
        // Second walk covers forward references on phi back edges too.
        // No removed ID appears in annotations or debug names.
        for block in blocks {
            block.instructions.retain_mut(|i| {
                if i.result_id.is_some_and(|id| self.values[id as usize].remove) {
                    return false;
                }
                for op in &mut i.operands {
                    if let IdRef(id) | Operand::IdScope(id) | Operand::IdMemorySemantics(id) = op {
                        let replacement = self.values[*id as usize].replacement;
                        if replacement != 0 {
                            *id = replacement;
                        }
                    }
                }
                true
            });
        }
    }
}

pub(super) fn run(module: &mut Module, entry: Word, record: Word, base: Option<Word>, uint: Word, addresses: &HashMap<usize, (Word, Word)>) {
    let Some(mut pass) = Pass::new(module, record, base, uint) else {
        return;
    };
    let Some(f) = module.functions.iter_mut().find(|f| f.def_id() == Some(entry)) else {
        return;
    };
    let Some(tree) = dominators(&f.blocks) else { return };
    let _ = pass.delay_preloads(&mut f.blocks, &tree, addresses);
    if pass.plan(&f.blocks, &tree.children) {
        pass.apply(&mut f.blocks);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::binary::Assemble;
    use rspirv::dr::Builder;
    use rspirv::spirv::{
        AddressingModel, Capability, ExecutionMode, ExecutionModel, FunctionControl, LoopControl, MemoryAccess, MemoryModel,
        SelectionControl, StorageClass,
    };

    struct Program {
        b: Builder,
        func: Word,
        uint: Word,
        boolean: Word,
        record: Word,
        ptr: Word,
        zero: Word,
        base: Option<Word>,
        out: Word,
        addresses: HashMap<usize, (Word, Word)>,
    }

    impl Program {
        fn new() -> Self {
            let mut b = Builder::new();
            b.set_version(1, 3);
            b.capability(Capability::Shader);
            b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
            let uint = b.type_int(32, 0);
            let boolean = b.type_bool();
            let zero = b.constant_bit32(uint, 0);
            let arr = b.type_runtime_array(uint);
            b.decorate(arr, Decoration::ArrayStride, [LiteralBit32(4)]);
            let st = b.type_struct([arr]);
            b.decorate(st, Decoration::Block, []);
            b.member_decorate(st, 0, Decoration::Offset, [LiteralBit32(0)]);
            let block = b.type_pointer(None, StorageClass::StorageBuffer, st);
            let ptr = b.type_pointer(None, StorageClass::StorageBuffer, uint);
            let record = b.variable(block, None, StorageClass::StorageBuffer, None);
            b.decorate(record, Decoration::DescriptorSet, [LiteralBit32(0)]);
            b.decorate(record, Decoration::Binding, [LiteralBit32(0)]);
            b.decorate(record, Decoration::NonWritable, []);
            let void = b.type_void();
            let ty = b.type_function(void, []);
            let func = b.begin_function(void, None, FunctionControl::NONE, ty).unwrap();
            b.entry_point(ExecutionModel::GLCompute, func, "main", []);
            b.execution_mode(func, ExecutionMode::LocalSize, [1, 1, 1]);
            b.begin_block(None).unwrap();
            let ft = b.type_pointer(None, StorageClass::Function, uint);
            let out = b.variable(ft, None, StorageClass::Function, None);
            Self {
                b,
                func,
                uint,
                boolean,
                record,
                ptr,
                zero,
                base: None,
                out,
                addresses: HashMap::default(),
            }
        }

        fn address(&mut self, offset: Word) -> Word {
            let index = match self.base {
                Some(base) => self.b.i_add(self.uint, None, base, offset).unwrap(),
                None => offset,
            };
            self.b.access_chain(self.ptr, None, self.record, [self.zero, index]).unwrap()
        }

        fn read(&mut self, offset: u32) -> Word {
            let k = self.b.constant_bit32(self.uint, offset);
            let p = self.address(k);
            self.b.load(self.uint, None, p, None, []).unwrap()
        }

        fn buffer(&mut self) -> (Word, Word) {
            self.b.capability(Capability::Int64);
            let pair = self.b.type_vector(self.uint, 2);
            let wide = self.b.type_int(64, 0);
            let (lo, hi, size) = (self.read(1), self.read(2), self.read(3));
            let words = self.b.composite_construct(pair, None, [lo, hi]).unwrap();
            let address = self.b.bitcast(wide, None, words).unwrap();
            self.addresses.insert(0, (address, size));
            (address, size)
        }

        fn next_block(&mut self) {
            let next = self.b.id();
            self.b.branch(next).unwrap();
            self.b.begin_block(Some(next)).unwrap();
        }

        fn checked_offset(&mut self, width: Word, fallback: Word) -> Word {
            let (u, b) = (self.uint, self.boolean);
            let (idx, stride, limit, bias, range) = (self.read(0), self.read(1), self.read(2), self.read(3), self.read(4));
            let valid = self.b.u_less_than(b, None, idx, limit).unwrap();
            let product = self.b.i_mul(u, None, idx, stride).unwrap();
            let offset = self.b.i_add(u, None, product, bias).unwrap();
            let fits = self.b.u_greater_than_equal(b, None, range, width).unwrap();
            let end = self.b.i_sub(u, None, range, width).unwrap();
            let le = self.b.u_less_than_equal(b, None, offset, end).unwrap();
            let inside = self.b.logical_and(b, None, fits, le).unwrap();
            let ok = self.b.logical_and(b, None, valid, inside).unwrap();
            self.b.select(u, None, ok, offset, fallback).unwrap()
        }

        fn finish(mut self) -> (Module, Module) {
            self.b.ret().unwrap();
            self.b.end_function().unwrap();
            let original = self.b.module();
            let mut after = original.clone();
            run(&mut after, self.func, self.record, self.base, self.uint, &self.addresses);
            (original, after)
        }
    }

    fn count(m: &Module, op: Op) -> usize {
        m.all_inst_iter().filter(|i| i.class.opcode == op).count()
    }

    // Evaluate just the straight-line test programs. Compare all output
    // stores, including their order, rather than only instruction counts.
    fn outputs(m: &Module, words: &[u32]) -> Vec<u32> {
        let mut v = vec![0u32; m.header.as_ref().unwrap().bound as usize];
        let mut out = vec![];
        for i in m.all_inst_iter() {
            let arg = |n: usize| v[id_ref(&i.operands[n]).unwrap() as usize];
            let value = match i.class.opcode {
                Op::Constant => i.operands[0].unwrap_literal_bit32(),
                Op::ConstantTrue => 1,
                Op::ConstantFalse => 0,
                Op::AccessChain => arg(2),
                Op::Load => words[arg(0) as usize],
                Op::IAdd => arg(0).wrapping_add(arg(1)),
                Op::IMul => arg(0).wrapping_mul(arg(1)),
                Op::ISub => arg(0).wrapping_sub(arg(1)),
                Op::ULessThan => u32::from(arg(0) < arg(1)),
                Op::ULessThanEqual => u32::from(arg(0) <= arg(1)),
                Op::UGreaterThanEqual => u32::from(arg(0) >= arg(1)),
                Op::LogicalAnd => arg(0) & arg(1),
                Op::Select => {
                    if arg(0) != 0 {
                        arg(1)
                    } else {
                        arg(2)
                    }
                }
                Op::Store => {
                    out.push(arg(1));
                    continue;
                }
                _ => continue,
            };
            v[i.result_id.unwrap() as usize] = value;
        }
        out
    }

    #[test]
    fn delayed_preload_moves_the_original_words_together_before_use() {
        for relative in [false, true] {
            let mut p = Program::new();
            if relative {
                p.base = Some(p.read(0));
            }
            let (address, size) = p.buffer();
            p.next_block();
            p.next_block();
            let low = p.b.u_convert(p.uint, None, address).unwrap();
            p.b.store(p.out, low, None, []).unwrap();
            p.b.store(p.out, size, None, []).unwrap();
            let (before, mut after) = p.finish();
            assert_eq!(count(&after, Op::Load), count(&before, Op::Load));
            let blocks = &mut after.functions[0].blocks;
            let n = if relative { 11 } else { 8 };
            assert_eq!(blocks[1].instructions.len(), n + 1);
            // Undo only the relocation. This checks both halves, the
            // selected command base, range, consumers and all other code.
            let moved = blocks[1].instructions.drain(..n).collect::<Vec<_>>();
            let branch = blocks[0].instructions.len() - 1;
            blocks[0].instructions.splice(branch..branch, moved);
            assert_eq!(before.assemble(), after.assemble());
        }
    }

    #[test]
    fn delayed_preload_stays_outside_the_loop() {
        let mut p = Program::new();
        let (_, size) = p.buffer();
        p.next_block();
        let (header, body, next, exit) = (p.b.id(), p.b.id(), p.b.id(), p.b.id());
        let cond = p.b.constant_false(p.boolean);
        p.b.branch(header).unwrap();
        p.b.begin_block(Some(header)).unwrap();
        p.b.loop_merge(exit, next, LoopControl::NONE, []).unwrap();
        p.b.branch_conditional(cond, body, exit, []).unwrap();
        p.b.begin_block(Some(body)).unwrap();
        p.b.store(p.out, size, None, []).unwrap();
        p.b.branch(next).unwrap();
        p.b.begin_block(Some(next)).unwrap();
        p.b.branch(header).unwrap();
        p.b.begin_block(Some(exit)).unwrap();
        let (before, after) = p.finish();
        let blocks = &after.functions[0].blocks;
        assert_eq!(blocks[1].instructions.iter().filter(|i| i.class.opcode == Op::Load).count(), 3);
        assert_eq!(count(&after, Op::Load), 3);
        assert_eq!(before.functions[0].blocks[2].assemble(), blocks[2].assemble());
    }

    #[test]
    fn delayed_preload_keeps_early_or_decorated_values_at_entry() {
        for early in [true, false] {
            let mut p = Program::new();
            let (address, size) = p.buffer();
            if early {
                p.b.store(p.out, size, None, []).unwrap();
            } else {
                p.b.name(address, "pinned");
            }
            p.next_block();
            p.next_block();
            let low = p.b.u_convert(p.uint, None, address).unwrap();
            p.b.store(p.out, low, None, []).unwrap();
            let (before, after) = p.finish();
            assert_eq!(before.assemble(), after.assemble());
        }
    }

    #[test]
    fn checked_offsets_share_only_identical_widths_and_inputs() {
        let mut p = Program::new();
        let wide = p.b.constant_bit32(p.uint, 4);
        let byte = p.b.constant_bit32(p.uint, 1);
        let miss = p.b.constant_bit32(p.uint, u32::MAX);
        for width in [wide, wide, byte] {
            let off = p.checked_offset(width, miss);
            p.b.store(p.out, off, None, []).unwrap();
        }
        let (before, after) = p.finish();
        assert_eq!(count(&after, Op::Load), 5);
        assert_eq!(count(&after, Op::IMul), 1);
        assert_eq!(count(&after, Op::ULessThan), 1);
        assert_eq!(count(&after, Op::ISub), 2);
        assert_eq!(count(&after, Op::UGreaterThanEqual), 2);
        assert_eq!(count(&after, Op::Select), 2);
        let no = u32::MAX;
        for (data, expected) in [
            ([0, 4, 1, 0, 0], [no, no, no]),
            ([0, 4, 1, 0, 3], [no, no, 0]),
            ([1, 4, 2, 1, 9], [5, 5, 5]),
            ([1, 4, 2, 1, 8], [no, no, 5]),
            ([1 << 31, 2, 2, 0, 4], [no, no, no]),
            ([1 << 31, 2, u32::MAX, 0, 4], [0, 0, 0]),
            ([1, u32::MAX, 2, 2, 5], [1, 1, 1]),
        ] {
            assert_eq!(outputs(&before, &data), expected);
            assert_eq!(outputs(&after, &data), expected);
        }
    }

    #[test]
    fn cross_block_math_reuses_the_dominating_value() {
        let mut p = Program::new();
        let width = p.b.constant_bit32(p.uint, 4);
        let first = p.checked_offset(width, p.zero);
        let next = p.b.id();
        p.b.branch(next).unwrap();
        p.b.begin_block(Some(next)).unwrap();
        let again = p.checked_offset(width, p.zero);
        p.b.store(p.out, again, None, []).unwrap();
        let out = p.out;
        let (_, after) = p.finish();
        let body = &after.functions[0].blocks[1].instructions;
        assert_eq!(body.len(), 2);
        assert_eq!(body[0].operands, [IdRef(out), IdRef(first)]);
    }

    #[test]
    fn changed_inputs_and_unrelated_math_stay_byte_identical() {
        let mut p = Program::new();
        let x = p.read(0);
        let y = p.read(1);
        let a = p.b.i_sub(p.uint, None, x, y).unwrap();
        let b = p.b.i_sub(p.uint, None, y, x).unwrap();
        let c = p.b.i_add(p.uint, None, x, y).unwrap();
        for id in [a, b, c] {
            p.b.store(p.out, id, None, []).unwrap();
        }
        for _ in 0..2 {
            let register = p.b.load(p.uint, None, p.out, None, []).unwrap();
            let biased = p.b.i_add(p.uint, None, x, register).unwrap();
            p.b.store(p.out, biased, None, []).unwrap();
            p.b.i_add(p.uint, None, p.zero, p.zero).unwrap();
        }
        let (before, after) = p.finish();
        assert_eq!(before.assemble(), after.assemble());
    }

    #[test]
    fn selected_member_and_offsets_stay_distinct() {
        for single in [false, true] {
            let mut p = Program::new();
            let member = p.b.constant_bit32(p.uint, 2);
            let cond = if single {
                p.b.constant_true(p.boolean)
            } else {
                p.b.constant_false(p.boolean)
            };
            p.base = Some(p.b.select(p.uint, None, cond, member, p.zero).unwrap());
            let selected = p.base;
            let x = p.read(0);
            p.b.store(p.out, x, None, []).unwrap();
            let y = p.read(1);
            let again = p.read(0);
            let sum = p.b.i_add(p.uint, None, y, again).unwrap();
            p.b.store(p.out, sum, None, []).unwrap();
            // A neighbor selected with a different SSA base.
            p.base = Some(p.b.select(p.uint, None, cond, p.zero, member).unwrap());
            let neighbor = p.read(0);
            p.b.store(p.out, neighbor, None, []).unwrap();
            // Optimize with the original base, just as the entry point does.
            p.base = selected;
            let (before, after) = p.finish();
            let data = [u32::MAX, 1, 4, 7];
            assert_eq!(outputs(&before, &data), outputs(&after, &data));
            assert_eq!(
                outputs(&after, &data),
                if single { vec![4, 11, u32::MAX] } else { vec![u32::MAX, 0, 4] }
            );
            assert_eq!(count(&after, Op::Load), 3);
            assert_eq!(count(&after, Op::AccessChain), 3);
            assert_eq!(count(&before, Op::IAdd), count(&after, Op::IAdd) + 1);
        }
    }

    #[test]
    fn diamond_keeps_branch_local_reads_and_rewrites_phi_inputs() {
        let mut p = Program::new();
        let first = p.read(0);
        let cond = p.b.constant_true(p.boolean);
        let (yes, no, join) = (p.b.id(), p.b.id(), p.b.id());
        p.b.selection_merge(join, SelectionControl::NONE).unwrap();
        p.b.branch_conditional(cond, yes, no, []).unwrap();
        p.b.begin_block(Some(yes)).unwrap();
        let a = p.read(0);
        p.read(1);
        p.b.branch(join).unwrap();
        p.b.begin_block(Some(no)).unwrap();
        let b = p.read(0);
        p.b.branch(join).unwrap();
        p.b.begin_block(Some(join)).unwrap();
        p.b.phi(p.uint, None, [(a, yes), (b, no)]).unwrap();
        let local = p.read(1);
        let again = p.read(0);
        p.b.store(p.out, local, None, []).unwrap();
        p.b.store(p.out, again, None, []).unwrap();
        let (_, after) = p.finish();
        assert_eq!(count(&after, Op::Load), 3);
        let join = &after.functions[0].blocks[3].instructions;
        assert_eq!(join[0].operands, [IdRef(first), IdRef(yes), IdRef(first), IdRef(no)]);
        assert_eq!(join[3].operands[1], IdRef(local));
        assert_eq!(join[4].operands[1], IdRef(first));
    }

    #[test]
    fn loop_back_edge_and_switch_literals() {
        let mut p = Program::new();
        let entry = p.b.module_ref().functions[0].blocks[0].label_id().unwrap();
        let first = p.read(1);
        let (header, body, next, exit) = (p.b.id(), p.b.id(), p.b.id(), p.b.id());
        let back = p.b.id();
        let cond = p.b.constant_false(p.boolean);
        p.b.branch(header).unwrap();
        p.b.begin_block(Some(header)).unwrap();
        p.b.phi(p.uint, None, [(first, entry), (back, next)]).unwrap();
        p.b.loop_merge(exit, next, LoopControl::NONE, []).unwrap();
        p.b.branch_conditional(cond, body, exit, []).unwrap();
        p.b.begin_block(Some(body)).unwrap();
        p.read(2);
        p.b.branch(next).unwrap();
        p.b.begin_block(Some(next)).unwrap();
        let one = p.b.constant_bit32(p.uint, 1);
        let ptr = p.address(one);
        p.b.load(p.uint, Some(back), ptr, None, []).unwrap();
        p.b.branch(header).unwrap();
        p.b.begin_block(Some(exit)).unwrap();
        p.read(2);
        let selector = p.read(1);
        let done = p.b.id();
        p.b.selection_merge(done, SelectionControl::NONE).unwrap();
        p.b.switch(selector, done, [(LiteralBit32(selector), done)]).unwrap();
        p.b.begin_block(Some(done)).unwrap();
        let (_, after) = p.finish();
        assert_eq!(count(&after, Op::Load), 3);
        let blocks = &after.functions[0].blocks;
        assert_eq!(blocks[1].instructions[0].operands[2], IdRef(first));
        let switch = blocks[4].instructions.last().unwrap();
        assert_eq!(
            switch.operands,
            [IdRef(first), IdRef(done), LiteralBit32(selector), IdRef(done)]
        );
    }

    #[test]
    fn unexpected_write_disables_the_pass_even_with_nonwritable() {
        let mut p = Program::new();
        let a = p.read(1);
        let ptr = p.address(a);
        // Deliberately violate the read-only contract. Do not trust the
        // decoration when the generated instructions contradict it.
        p.b.store(ptr, p.zero, None, []).unwrap();
        let b = p.read(1);
        p.b.store(p.out, b, None, []).unwrap();
        let (before, after) = p.finish();
        assert_eq!(before.assemble(), after.assemble());
    }

    #[test]
    fn dynamic_special_and_decorated_reads_remain_byte_identical() {
        let mut p = Program::new();
        let dynamic = p.read(0);
        for _ in 0..2 {
            let ptr = p.address(dynamic);
            p.b.load(p.uint, None, ptr, None, []).unwrap();
        }
        let ptr = p.address(p.zero);
        p.b.load(p.uint, None, ptr, Some(MemoryAccess::VOLATILE), []).unwrap();
        let named = p.read(0);
        p.b.name(named, "debug");
        let decorated = p.read(0);
        p.b.extension("SPV_EXT_descriptor_indexing");
        p.b.capability(Capability::ShaderNonUniform);
        p.b.decorate(decorated, Decoration::NonUniform, []);
        let (before, after) = p.finish();
        assert_eq!(before.assemble(), after.assemble());
    }
}
