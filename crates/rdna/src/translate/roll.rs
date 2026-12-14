//! Fold a long, already unrolled sequence of closed compute regions into one counted loop.
//! This runs after all emission and witnessing. The input is the translator's own well-formed
//! module. There is no attempt to decode, validate or repair arbitrary SPIR-V.
//!
//! Each region begins at a simple loop header and ends at the branch to the next such header.
//! The headers have no Phi. This gives us two seams at which to change predecessors without
//! rewriting incoming values. Internal merges, Phis and back edges must match as ordinary IDs.
//! Registers are left in memory. No value defined inside may be used outside the same copy.

use rspirv::dr::{Block, Instruction as I, Module, Operand as O};
use rspirv::spirv::{Decoration, LoopControl, Op, Word};
use std::collections::BTreeMap;

#[path = "roll_guard.rs"]
mod guard;

// Avoid indexing ordinary shaders or adding counter overhead to small runs.
const MIN_IDS: Word = 65_536;
const MIN_BODY: usize = 1_024;
const MIN_COPIES: usize = 8;
const MAX_CHANGES: usize = 32;

#[derive(Clone, Copy, Default)]
struct Id {
    owner: u32, // first block of the region, zero outside
    slot: u32,  // relative definition number, including labels
    uses: u32,
    literal: Option<Word>,
    label: bool,
    precise: bool,
    local: bool,
    readable: bool,
}

fn reference(o: &O) -> Option<Word> {
    match *o {
        O::IdRef(id) | O::IdMemorySemantics(id) | O::IdScope(id) => Some(id),
        _ => None,
    }
}

fn no_contraction(i: &I) -> Option<Word> {
    match (i.class.opcode, i.operands.as_slice()) {
        (Op::Decorate, [O::IdRef(id), O::Decoration(Decoration::NoContraction)]) => Some(*id),
        _ => None,
    }
}

fn index(m: &Module, bound: Word, uint: Word) -> Vec<Id> {
    let mut ids = vec![Id::default(); bound as usize];
    for i in &m.types_global_values {
        if let (Op::Constant, Some(t), Some(id), [O::LiteralBit32(v)]) =
            (i.class.opcode, i.result_type, i.result_id, i.operands.as_slice())
        {
            if t == uint {
                ids[id as usize].literal = Some(*v);
            }
        }
    }
    for i in &m.annotations {
        // Annotated constants cannot become induction variables.
        for id in i.operands.iter().filter_map(reference) {
            ids[id as usize].literal = None;
        }
    }
    for i in m.all_inst_iter() {
        if let Some(id) = no_contraction(i) {
            ids[id as usize].precise = true;
            continue;
        }
        if i.class.opcode == Op::Label {
            ids[i.result_id.unwrap() as usize].label = true;
        }
        for id in i.operands.iter().filter_map(reference) {
            ids[id as usize].uses += 1;
        }
    }
    ids
}

struct Allowed {
    glsl: Word,
    helpers: [Option<Word>; 3],
    vote_ptr: Option<Word>,
}

impl Allowed {
    fn accepts(&self, i: &I) -> bool {
        use Op::*;
        match i.class.opcode {
            // No barriers, atomics, derivatives, subgroup or termination instructions. The only
            // callees are raw unpack and the existing refusal helpers. The latter are correct
            // for any set of lanes (as for partial_tail), and do not return data to the shader.
            FunctionCall => matches!(i.operands.first(), Some(O::IdRef(f)) if self.helpers.contains(&Some(*f))),
            ExtInst => i.operands.first() == Some(&O::IdRef(self.glsl)),
            Label | LoopMerge | SelectionMerge | Branch | BranchConditional | Switch | Phi | Load | Store | ConvertUToPtr
            | AccessChain | ImageFetch | VectorExtractDynamic | CompositeExtract | CompositeConstruct | Bitcast | UConvert
            | ConvertFToU | ConvertUToF | LogicalAnd | LogicalNot | LogicalOr | IEqual | INotEqual | ULessThan | ULessThanEqual
            | UGreaterThan | UGreaterThanEqual | Select | ShiftLeftLogical | ShiftRightLogical | BitwiseAnd | BitwiseXor
            | BitwiseOr | IAdd | ISub | IMul | UMulExtended | UMod | FMul | FAdd | FSub | FOrdGreaterThanEqual | FOrdLessThan => {
                true
            }
            _ => false,
        }
    }
}

fn instructions(blocks: &[Block]) -> impl Iterator<Item = &I> {
    blocks.iter().flat_map(|b| b.label.iter().chain(&b.instructions))
}

fn seam(blocks: &[Block], n: usize) -> bool {
    n != 0
        && matches!(&blocks[n].instructions[..], [a, b] if a.class.opcode == Op::LoopMerge && b.class.opcode == Op::Branch)
        && blocks[n - 1]
            .instructions
            .last()
            .is_some_and(|i| i.class.opcode == Op::Branch && i.operands == [O::IdRef(blocks[n].label_id().unwrap())])
}

// Recognize only the conditional OR and join in wave_any. This is a further
// restriction on uniform rolling. The guarded transform still rejects both ops.
fn vote_pair(body: &[Block], ids: &[Id], ptr: Word) -> bool {
    use O::{IdMemorySemantics as M, IdRef as R, IdScope as S};
    use rspirv::spirv::{MemorySemantics, Scope, SelectionControl};
    let literal = |id: Word| ids[id as usize].literal;
    let wg = Some(Scope::Workgroup as Word);
    let order = (MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits();
    body.windows(3).any(|w| {
        let [access, vote, out] = w[1].instructions.as_slice() else { return false };
        if vote.class.opcode != Op::AtomicOr {
            return false;
        }
        let [.., sel, br] = w[0].instructions.as_slice() else { return false };
        let [bar, read, load, ..] = w[2].instructions.as_slice() else { return false };
        let [R(p), S(scope), M(sem), R(one)] = vote.operands.as_slice() else { return false };
        let [S(exec), S(memory), M(flags)] = bar.operands.as_slice() else { return false };
        let join = w[2].label_id().unwrap();
        sel.class.opcode == Op::SelectionMerge
            && sel.operands == [R(join), O::SelectionControl(SelectionControl::NONE)]
            && br.class.opcode == Op::BranchConditional
            && matches!(br.operands.as_slice(), [R(_), R(t), R(f)] if Some(*t) == w[1].label_id() && *f == join)
            && access.class.opcode == Op::AccessChain
            && access.result_type == Some(ptr)
            && access.result_id == Some(*p)
            && ids[vote.result_id.unwrap() as usize].uses == 0
            && literal(*scope) == wg && literal(*sem) == Some(0) && literal(*one) == Some(1)
            && out.class.opcode == Op::Branch && out.operands == [R(join)]
            && bar.class.opcode == Op::ControlBarrier
            && literal(*exec) == wg && literal(*memory) == wg && literal(*flags) == Some(order)
            && read.class.opcode == Op::AccessChain
            && read.result_type == Some(ptr)
            && read.operands == access.operands
            && load.class.opcode == Op::Load && load.operands == [R(read.result_id.unwrap())]
    })
}

fn closed(blocks: &[Block], start: usize, end: usize, ids: &mut [Id], allowed: &Allowed) -> bool {
    let body = &blocks[start..end];
    let owner = start as u32;
    let entry = body[0].label_id().unwrap();
    // Check both directions independently. A later block can use an ID even if there is no
    // explicit branch to it here (e.g. a decoration, a Phi or a surrounding merge).
    let mut size = 0;
    let mut sync = (0usize, 0usize);
    for (pos, i) in instructions(body).enumerate() {
        match i.class.opcode {
            Op::AtomicOr => sync.0 += 1,
            Op::ControlBarrier => sync.1 += 1,
            Op::LoopMerge if pos != 1 => return false,
            _ if !allowed.accepts(i) => return false,
            _ => {}
        }
        if let Some(id) = i.result_id {
            ids[id as usize].owner = owner;
            ids[id as usize].slot = pos as u32;
        }
        size += 1;
    }
    if size < MIN_BODY {
        return false;
    }
    // One entry and one exit, no escaping values or early exits. The new
    // counter has the same constant limit in every lane. Iteration k follows
    // precisely the control edges of copy k, including its inner back edges.
    // Neither the scope nor the semantics can be induction operands. The
    // vote slot counter, the vote itself and the subsequent clear stay in
    // place. There is no new barrier or speculative work on the exit edge.
    if sync != (0, 0) && !(sync == (1, 1) && allowed.vote_ptr.is_some_and(|p| vote_pair(body, ids, p))) {
        return false;
    }
    // Exclude just the verified final unconditional branch to the next header.
    for i in instructions(body).take(size - 1) {
        for id in i.operands.iter().filter_map(reference) {
            let info = &mut ids[id as usize];
            if info.owner == owner {
                info.uses -= 1;
            } else if info.label {
                return false;
            }
        }
    }
    instructions(body)
        .filter_map(|i| i.result_id)
        .all(|id| ids[id as usize].uses == u32::from(id == entry))
}

#[derive(Debug, PartialEq, Eq)]
struct Change {
    block: usize,
    instruction: usize,
    operand: usize,
    step: Word,
}

// Compare adjacent copies. A run requires the *same list* of changes on every transition.
// This catches a constant one time and varying the next, and does not assume a fixed ID stride.
fn compare(blocks: &[Block], ids: &[Id], a: usize, b: usize, c: usize, guarded: bool) -> Option<Vec<Change>> {
    if b - a != c - b {
        return None;
    }
    let mut changes = Vec::new();
    let exits = guarded.then(|| {
        [
            (guard::merge(&blocks[a]), guard::merge(&blocks[b])),
            (blocks[b].label_id().unwrap(), blocks[c].label_id().unwrap()),
        ]
    });
    for (block, (left, right)) in blocks[a..b].iter().zip(&blocks[b..c]).enumerate() {
        if left.instructions.len() != right.instructions.len() {
            return None;
        }
        for (instruction, (x, y)) in left.instructions.iter().zip(&right.instructions).enumerate() {
            if a + block + 1 == b && instruction + 1 == left.instructions.len() {
                break; // seam checked the exit
            }
            if x.class.opcode != y.class.opcode
                || x.result_type != y.result_type
                || x.result_id.map(|id| ids[id as usize].precise) != y.result_id.map(|id| ids[id as usize].precise)
                || x.operands.len() != y.operands.len()
            {
                return None;
            }
            for (operand, (p, q)) in x.operands.iter().zip(&y.operands).enumerate() {
                if p == q {
                    continue;
                }
                let (O::IdRef(u), O::IdRef(v)) = (p, q) else { return None };
                let (l, r) = (&ids[*u as usize], &ids[*v as usize]);
                if l.owner == a as u32 && r.owner == b as u32 && l.slot == r.slot {
                    continue;
                }
                if exits.is_some_and(|pairs| pairs.contains(&(*u, *v))) {
                    continue;
                }
                // Change only scalar data. Never synthesize a descriptor index, literal,
                // pointer, image operand, switch case, scope, memory mask or control edge.
                if !matches!(
                    (x.class.opcode, operand),
                    (Op::Store | Op::IEqual, 1) | (Op::Select, 1 | 2) | (Op::UConvert, 0)
                ) || changes.len() == MAX_CHANGES
                {
                    return None;
                }
                let step = r.literal?.checked_sub(l.literal?)?;
                if step == 0 {
                    return None;
                }
                changes.push(Change {
                    block,
                    instruction,
                    operand,
                    step,
                });
            }
        }
    }
    Some(changes)
}

struct Run {
    start: usize,
    second: usize,
    end: usize,
    changes: Vec<Change>,
    guarded: bool,
}

fn find(blocks: &[Block], seams: &[usize], ids: &mut [Id], allowed: &Allowed, guarded: bool) -> Option<Run> {
    let mut previous = false;
    let mut current: Option<Run> = None;
    for (n, pair) in seams.windows(2).enumerate() {
        let (b, c) = (pair[0], pair[1]);
        let valid = if guarded {
            guard::closed(blocks, b, c, ids, allowed)
        } else {
            closed(blocks, b, c, ids, allowed)
        };
        if previous && valid {
            let a = seams[n - 1];
            if let Some(changes) = compare(blocks, ids, a, b, c, guarded) {
                if let Some(run) = &mut current {
                    if run.end == b && run.changes == changes {
                        run.end = c;
                        continue;
                    }
                }
                if current.as_ref().is_some_and(|r| r.trips() >= MIN_COPIES) {
                    return current;
                }
                current = Some(Run {
                    start: a,
                    second: b,
                    end: c,
                    changes,
                    guarded,
                });
            }
        }
        previous = valid;
    }
    current.filter(|r| r.trips() >= MIN_COPIES)
}

fn block(id: Word) -> Block {
    Block {
        label: Some(I::new(Op::Label, None, Some(id), vec![])),
        instructions: vec![],
    }
}

fn plain(op: Op, args: Vec<O>) -> I {
    I::new(op, None, None, args)
}

impl Run {
    fn trips(&self) -> usize {
        (self.end - self.start) / (self.second - self.start)
    }

    fn emit(self, m: &mut Module, ids: &[Id], uint: Word, boolean: Word) {
        use O::IdRef as R;
        let bound = &mut m.header.as_mut().unwrap().bound;
        let mut fresh = || {
            let v = *bound;
            *bound += 1;
            v
        };
        let blocks = &mut m.functions.last_mut().unwrap().blocks;
        let pre_index = if self.guarded { self.start } else { self.start - 1 };
        let pre = blocks[pre_index].label_id().unwrap();
        let body = blocks[pre_index + 1].label_id().unwrap();
        let after = blocks[self.end].label_id().unwrap();
        let (head, latch, merge, test) = (fresh(), fresh(), fresh(), fresh());
        let mut header = block(head);
        let mut cont = block(latch);
        let mut exit = block(merge);
        let mut constants = BTreeMap::new();
        let mut constant = |v| {
            *constants.entry(v).or_insert_with(|| {
                let id = fresh();
                m.types_global_values
                    .push(I::new(Op::Constant, Some(uint), Some(id), vec![O::LiteralBit32(v)]));
                id
            })
        };
        let zero = constant(0);
        let limit = constant(self.trips() as Word);
        let one = constant(1);
        let steps: Vec<_> = self.changes.iter().map(|c| constant(c.step)).collect();
        let mut induction = |initial, step| {
            let (value, next) = (fresh(), fresh());
            header.instructions.push(I::new(
                Op::Phi,
                Some(uint),
                Some(value),
                vec![R(initial), R(pre), R(next), R(latch)],
            ));
            cont.instructions
                .push(I::new(Op::IAdd, Some(uint), Some(next), vec![R(value), R(step)]));
            value
        };
        let counter = induction(zero, one);
        let mut values = BTreeMap::new();
        for (change, step) in self.changes.iter().zip(steps) {
            let slot = &mut blocks[self.start + change.block].instructions[change.instruction].operands[change.operand];
            let initial = slot.unwrap_id_ref();
            *slot = R(*values.entry((initial, step)).or_insert_with(|| induction(initial, step)));
        }
        let loop_merge = plain(
            Op::LoopMerge,
            vec![R(merge), R(latch), O::LoopControl(LoopControl::DONT_UNROLL)],
        );
        if self.guarded {
            // The old G and next G labels remain merge targets. Neither has an incoming Phi.
            let unwind = guard::merge(&blocks[self.start]);
            let first_e = ids[unwind as usize].slot as usize;
            let suffix_e = ids[guard::merge(&blocks[self.end]) as usize].slot as usize;
            let g = &mut blocks[self.start].instructions;
            header.instructions.extend(g.drain(..2)); // original Load and IEqual
            let eq = header.instructions.last().unwrap().result_id.unwrap();
            header.instructions.push(loop_merge);
            header
                .instructions
                .push(plain(Op::BranchConditional, vec![R(eq), R(body), R(merge)]));
            *g = vec![plain(Op::Branch, vec![R(head)])];
            blocks[self.second].instructions = vec![plain(Op::Branch, vec![R(latch)])];

            // Test after each success. There is no speculative (N + 1)st guard load.
            let next = cont.instructions[0].result_id.unwrap();
            cont.instructions
                .push(I::new(Op::IEqual, Some(boolean), Some(test), vec![R(next), R(limit)]));
            cont.instructions
                .push(plain(Op::BranchConditional, vec![R(test), R(merge), R(head)]));
            // Only the false edge of eq and the true edge of test reach this Phi.
            let complete = fresh();
            exit.instructions.push(I::new(
                Op::Phi,
                Some(boolean),
                Some(complete),
                vec![R(eq), R(head), R(test), R(latch)],
            ));
            exit.instructions.push(plain(
                Op::SelectionMerge,
                vec![R(unwind), O::SelectionControl(rspirv::spirv::SelectionControl::NONE)],
            ));
            exit.instructions
                .push(plain(Op::BranchConditional, vec![R(complete), R(after), R(unwind)]));
            blocks[suffix_e].instructions[0].operands[0] = R(unwind);
            blocks.drain(suffix_e + 1..first_e);
            blocks.splice(self.second + 1..self.end, [cont, exit]);
            blocks.insert(self.start + 1, header);
        } else {
            // The loop condition is uniform, regardless of per-invocation register contents.
            // The final increment is dead. Every value consumed in the body was checked above.
            header
                .instructions
                .push(I::new(Op::ULessThan, Some(boolean), Some(test), vec![R(counter), R(limit)]));
            header.instructions.push(loop_merge);
            header
                .instructions
                .push(plain(Op::BranchConditional, vec![R(test), R(body), R(merge)]));
            cont.instructions.push(plain(Op::Branch, vec![R(head)]));
            exit.instructions.push(plain(Op::Branch, vec![R(after)]));
            blocks[self.start - 1].instructions.last_mut().unwrap().operands[0] = R(head);
            blocks[self.second - 1].instructions.last_mut().unwrap().operands[0] = R(latch);
            blocks.splice(self.second..self.end, [cont, exit]);
            blocks.insert(self.start, header);
        }
        // Only matched NoContraction decorations can reference deleted definitions.
        m.annotations
            .retain(|i| !no_contraction(i).is_some_and(|id| (self.second..self.end).contains(&(ids[id as usize].owner as usize))));
    }
}

pub(super) fn compute(m: &mut Module, entry: Word, uint: Word, boolean: Word, glsl: Word, helpers: [Option<Word>; 3]) {
    let Some(bound) = m.header.as_ref().map(|h| h.bound) else {
        return;
    };
    // At most four control IDs, three fixed constants, two counter IDs and three
    // IDs per varying operand (one step constant and two induction IDs).
    if !(MIN_IDS..=0x3f_ffff - (9 + 3 * MAX_CHANGES as Word)).contains(&bound) {
        return;
    }
    let Some(f) = m.functions.last().filter(|f| f.def_id() == Some(entry)) else {
        return;
    };
    let seams: Vec<_> = (1..f.blocks.len()).filter(|&n| seam(&f.blocks, n)).collect();
    let mut allowed = Allowed { glsl, helpers, vote_ptr: None };
    if seams.len() > MIN_COPIES {
        allowed.vote_ptr = m.types_global_values.iter().find_map(|i| {
            (i.class.opcode == Op::TypePointer
                && i.operands == [O::StorageClass(rspirv::spirv::StorageClass::Workgroup), O::IdRef(uint)])
                .then_some(i.result_id)
                .flatten()
        });
        let mut ids = index(m, bound, uint);
        if let Some(run) = find(&f.blocks, &seams, &mut ids, &allowed, false) {
            run.emit(m, &ids, uint, boolean);
        }
    }
    guard::compute(m, uint, boolean, &allowed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{
        binary::Assemble,
        dr::{self, Builder},
        spirv::*,
    };

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Normal,
        OtherRegister,
        Escape,
        NonAffine,
        DifferentInput,
        Precision,
        Barrier,
        Vote,
        WrongVoteOrder,
        Decoration,
        OpenMerge,
        Small,
    }

    fn fixture(case: Case) -> (Module, Word, Word, Word) {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
        let void = b.type_void();
        let ty = b.type_function(void, []);
        let boolean = b.type_bool();
        let uint = b.type_int(32, 0);
        let float = b.type_float(32, None);
        let ptr = b.type_pointer(None, StorageClass::Function, uint);
        let yes = b.constant_true(boolean);
        let zero = b.constant_bit32(uint, 0);
        let one = b.constant_bit32(uint, 1);
        let flt = b.constant_bit32(float, 0);
        let vote = matches!(case, Case::Vote | Case::WrongVoteOrder).then(|| {
            let arr = b.type_array(uint, one);
            let array_ptr = b.type_pointer(None, StorageClass::Workgroup, arr);
            let p = b.type_pointer(None, StorageClass::Workgroup, uint);
            let wg = b.constant_bit32(uint, Scope::Workgroup as u32);
            let order = MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY;
            let flags = b.constant_bit32(uint, order.bits());
            (b.variable(array_ptr, None, StorageClass::Workgroup, None), p, wg, flags)
        });
        let entry = b.begin_function(void, None, FunctionControl::NONE, ty).unwrap();
        b.entry_point(ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
        b.begin_block(None).unwrap();
        let reg = b.variable(ptr, None, StorageClass::Function, None);
        let other = b.variable(ptr, None, StorageClass::Function, None);
        let mut saved = zero;
        let last = b.id();
        for n in 0..=MIN_COPIES {
            let middle = n == MIN_COPIES / 2;
            let (head, body, cont, done) = (b.id(), b.id(), b.id(), b.id());
            b.branch(head).unwrap();
            b.begin_block(Some(head)).unwrap();
            b.loop_merge(done, cont, LoopControl::NONE, []).unwrap();
            b.branch(body).unwrap();
            b.begin_block(Some(body)).unwrap();
            b.branch_conditional(yes, done, cont, []).unwrap();
            b.begin_block(Some(cont)).unwrap();
            b.branch(head).unwrap();
            b.begin_block(Some(done)).unwrap();
            let (then_block, join) = (b.id(), b.id());
            b.selection_merge(
                if middle && matches!(case, Case::OpenMerge) {
                    last
                } else {
                    join
                },
                SelectionControl::NONE,
            )
            .unwrap();
            b.branch_conditional(yes, then_block, join, []).unwrap();
            b.begin_block(Some(then_block)).unwrap();
            b.branch(join).unwrap();
            b.begin_block(Some(join)).unwrap();
            let mut value = b.phi(uint, None, [(zero, done), (one, then_block)]).unwrap();
            for _ in 0..MIN_BODY {
                value = b.i_add(uint, None, value, one).unwrap();
            }
            if middle {
                saved = value;
            }
            let sum = b.f_add(float, None, flt, flt).unwrap();
            if !middle || !matches!(case, Case::Precision) {
                b.decorate(sum, Decoration::NoContraction, []);
            }
            if middle && matches!(case, Case::Decoration) {
                b.decorate(value, Decoration::RelaxedPrecision, []);
            }
            if let Some((array, ptr, wg, flags)) = vote {
                let (set, join) = (b.id(), b.id());
                b.selection_merge(join, SelectionControl::NONE).unwrap();
                b.branch_conditional(yes, set, join, []).unwrap();
                b.begin_block(Some(set)).unwrap();
                let p = b.access_chain(ptr, None, array, [zero]).unwrap();
                b.atomic_or(uint, None, p, wg, zero, one).unwrap();
                b.branch(join).unwrap();
                b.begin_block(Some(join)).unwrap();
                let semantics = if matches!(case, Case::WrongVoteOrder) { zero } else { flags };
                b.control_barrier(wg, wg, semantics).unwrap();
                let p = b.access_chain(ptr, None, array, [zero]).unwrap();
                b.load(uint, None, p, None, []).unwrap();
            }
            if matches!(case, Case::Barrier) {
                let wg = b.constant_bit32(uint, Scope::Workgroup as u32);
                let mem = b.constant_bit32(
                    uint,
                    (MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits(),
                );
                b.control_barrier(wg, wg, mem).unwrap();
            }
            let extra = u32::from(middle && matches!(case, Case::NonAffine));
            let pc = b.constant_bit32(uint, 100 + 7 * n as u32 + extra);
            b.i_add(uint, None, value, if matches!(case, Case::DifferentInput) { pc } else { one })
                .unwrap();
            b.store(
                if middle && matches!(case, Case::OtherRegister) {
                    other
                } else {
                    reg
                },
                pc,
                None,
                [],
            )
            .unwrap();
        }
        b.branch(last).unwrap();
        b.begin_block(Some(last)).unwrap();
        if matches!(case, Case::Escape) {
            b.store(reg, saved, None, []).unwrap();
        }
        b.ret().unwrap();
        b.end_function().unwrap();
        let mut m = b.module();
        // Avoid allocating an extra 56,000 dummy definitions to reach the production gate.
        if !matches!(case, Case::Small) {
            m.header.as_mut().unwrap().bound = MIN_IDS;
        }
        (m, entry, uint, boolean)
    }

    #[test]
    fn preserves_register_values_trip_count_internal_phi_precision_and_tail() {
        let (mut m, entry, uint, boolean) = fixture(Case::Normal);
        compute(&mut m, entry, uint, boolean, 0, [None; 3]);
        let m = dr::load_words(&m.assemble()).unwrap();
        let blocks = &m.functions[0].blocks;
        let h = &blocks[1].instructions;
        assert_eq!(
            h.iter().map(|i| i.class.opcode).collect::<Vec<_>>(),
            [Op::Phi, Op::Phi, Op::ULessThan, Op::LoopMerge, Op::BranchConditional]
        );
        assert_eq!(h[3].operands[2], O::LoopControl(LoopControl::DONT_UNROLL));
        let literal = |o: &O| {
            m.types_global_values
                .iter()
                .find(|i| i.result_id == Some(o.unwrap_id_ref()))
                .unwrap()
                .operands[0]
                .unwrap_literal_bit32()
        };
        assert_eq!(literal(&h[2].operands[1]), MIN_COPIES as u32);
        let latch = blocks
            .iter()
            .find(|b| b.label_id() == Some(h[3].operands[1].unwrap_id_ref()))
            .unwrap();
        for (k, (initial, step)) in [(0, 1), (100, 7)].into_iter().enumerate() {
            assert_eq!(literal(&h[k].operands[0]), initial);
            assert_eq!(h[k].operands[1], O::IdRef(blocks[0].label_id().unwrap()));
            assert_eq!(h[k].operands[2], O::IdRef(latch.instructions[k].result_id.unwrap()));
            assert_eq!(h[k].operands[3], O::IdRef(latch.label_id().unwrap()));
            assert_eq!(latch.instructions[k].operands[0], O::IdRef(h[k].result_id.unwrap()));
            assert_eq!(literal(&latch.instructions[k].operands[1]), step);
        }
        let stores: Vec<_> = instructions(blocks).filter(|i| i.class.opcode == Op::Store).collect();
        assert_eq!(stores.len(), 2);
        assert_eq!(stores[0].operands[1], O::IdRef(h[1].result_id.unwrap()));
        assert_eq!(literal(&stores[1].operands[1]), 100 + 7 * MIN_COPIES as u32);
        assert_eq!(m.annotations.len(), 2);
        assert_eq!(instructions(blocks).filter(|i| i.class.opcode == Op::Phi).count(), 4);
        let defs: std::collections::BTreeSet<_> = m.all_inst_iter().filter_map(|i| i.result_id).collect();
        assert!(
            m.all_inst_iter()
                .flat_map(|i| &i.operands)
                .filter_map(reference)
                .all(|id| defs.contains(&id))
        );
    }

    #[test]
    fn uniform_vote_keeps_the_original_barrier_operands_and_tail() {
        let (mut m, entry, uint, boolean) = fixture(Case::Vote);
        let sync = |m: &Module| {
            instructions(&m.functions[0].blocks)
                .filter(|i| matches!(i.class.opcode, Op::AtomicOr | Op::ControlBarrier))
                .cloned()
                .collect::<Vec<_>>()
        };
        let before = sync(&m);
        assert_eq!(before.len(), 2 * (MIN_COPIES + 1));
        compute(&mut m, entry, uint, boolean, 0, [None; 3]);
        let after = sync(&m);
        assert_eq!(after.len(), 4);
        assert_eq!(after[..2], before[..2]);
        assert_eq!(after[2..], before[before.len() - 2..]);
        assert_eq!(m.functions[0].blocks[1].instructions[2].class.opcode, Op::ULessThan);
    }

    #[test]
    fn rejects_open_mismatched_convergent_or_small_regions_byte_for_byte() {
        for case in [
            Case::OtherRegister,
            Case::Escape,
            Case::NonAffine,
            Case::DifferentInput,
            Case::Precision,
            Case::Barrier,
            Case::WrongVoteOrder,
            Case::Decoration,
            Case::OpenMerge,
            Case::Small,
        ] {
            let (mut m, entry, uint, boolean) = fixture(case);
            let before = m.assemble();
            compute(&mut m, entry, uint, boolean, 0, [None; 3]);
            assert!(before == m.assemble(), "{case:?}");
        }
    }
}
