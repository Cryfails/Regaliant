//! A second shape: G tests a register, entering one copy or unwinding to E.
//! Each inner selection merges at the next G. The empty E blocks branch to
//! the preceding E in reverse order. The last G and its suffix stay unrolled.

use super::*;
use O::IdRef as R;
use rspirv::spirv::{GlslStd450Op as Glsl, MemoryAccess, SelectionControl, StorageClass};

// Only called for a recognized guard.
pub(super) fn merge(g: &Block) -> Word {
    g.instructions[2].operands[0].unwrap_id_ref()
}

fn branch(b: &Block, dst: Word) -> bool {
    b.instructions
        .last()
        .is_some_and(|i| i.class.opcode == Op::Branch && i.operands == [R(dst)])
}

fn guard(blocks: &[Block], n: usize, ids: &[Id], uint: Word, boolean: Word) -> Option<usize> {
    let [load, eq, sel, br] = blocks[n].instructions.as_slice() else {
        return None;
    };
    let [R(reg)] = load.operands.as_slice() else { return None };
    let [R(value), R(expected)] = eq.operands.as_slice() else {
        return None;
    };
    let [R(e), flags] = sel.operands.as_slice() else { return None };
    let info = ids[*e as usize];
    let pos = info.slot as usize;
    let [out] = blocks.get(pos)?.instructions.as_slice() else {
        return None;
    };
    (load.class.opcode == Op::Load
        && load.result_type == Some(uint)
        && load.result_id == Some(*value)
        && ids[*reg as usize].local
        && eq.class.opcode == Op::IEqual
        && eq.result_type == Some(boolean)
        && ids[*expected as usize].literal.is_some()
        && sel.class.opcode == Op::SelectionMerge
        && *flags == O::SelectionControl(SelectionControl::NONE)
        && br.class.opcode == Op::BranchConditional
        && br.operands == [R(eq.result_id?), R(blocks.get(n + 1)?.label_id()?), R(*e)]
        && info.label
        && !info.precise
        && info.uses == 3
        && blocks[pos].label_id() == Some(*e)
        && out.class.opcode == Op::Branch
        && matches!(out.operands.as_slice(), [R(_)]))
    .then_some(pos)
}

fn safe_memory(i: &I, ids: &[Id]) -> bool {
    match (i.class.opcode, i.operands.as_slice()) {
        (Op::Store, [R(p), R(_)]) => ids[*p as usize].local,
        (Op::Load, [R(p)]) => ids[*p as usize].readable,
        (Op::Load, [R(p), O::MemoryAccess(flags), O::LiteralBit32(_)]) => {
            *flags == MemoryAccess::ALIGNED && ids[*p as usize].readable
        }
        (Op::ImageFetch, [R(_), R(_)]) => true,
        // Pointer-output and interpolation instructions are outside the local memory contract.
        (Op::ExtInst, [R(_), O::LiteralExtInstInteger(op), ..]) => !matches!(
            Glsl::from_u32(*op),
            None | Some(
                Glsl::Modf | Glsl::Frexp | Glsl::InterpolateAtCentroid | Glsl::InterpolateAtSample | Glsl::InterpolateAtOffset
            )
        ),
        (Op::Load | Op::Store | Op::ImageFetch | Op::ExtInst, _) => false,
        _ => true,
    }
}

pub(super) fn closed(blocks: &[Block], start: usize, end: usize, ids: &mut [Id], allowed: &Allowed) -> bool {
    let body = &blocks[start..end];
    let owner = start as u32;
    let entry = blocks[start].label_id().unwrap();
    let after = blocks[end].label_id().unwrap();
    let unwind = merge(&blocks[start]);
    let e = ids[unwind as usize].slot as usize;
    let next_e = ids[merge(&blocks[end]) as usize].slot as usize;
    if e != next_e + 1 || !branch(&blocks[next_e], unwind) || !branch(&blocks[end - 1], after) || ids[after as usize].uses != 3 {
        return false;
    }
    // The guard contributes two uses of E, this selection two of the next G,
    // and the final branch one of the next G. Reject any extra outbound edge.
    if !body.iter().any(|b| {
        matches!(b.instructions.as_slice(), [.., sel, br]
        if sel.class.opcode == Op::SelectionMerge
            && sel.operands == [R(after), O::SelectionControl(SelectionControl::NONE)]
            && br.class.opcode == Op::BranchConditional
            && matches!(br.operands.as_slice(), [R(_), R(_), R(dst)] if *dst == after))
    }) {
        return false;
    }
    let mut size = 0;
    let mut loops = 0;
    for (pos, i) in instructions(body).enumerate() {
        if !allowed.accepts(i) || !safe_memory(i, ids) {
            return false;
        }
        loops += usize::from(i.class.opcode == Op::LoopMerge);
        if let Some(id) = i.result_id {
            let info = &mut ids[id as usize];
            if info.label && info.precise {
                return false;
            }
            info.owner = owner;
            info.slot = pos as u32;
        }
        size += 1;
    }
    if size < MIN_BODY || loops != 1 {
        return false;
    }
    let mut exits = 0;
    for id in instructions(body).flat_map(|i| &i.operands).filter_map(reference) {
        let info = &mut ids[id as usize];
        if id == entry {
            return false; // G becomes a preheader, never an internal destination
        }
        if info.owner == owner {
            info.uses -= 1;
        } else if info.label {
            if id != after && id != unwind {
                return false;
            }
            exits += 1;
        }
    }
    exits == 5
        && instructions(body).filter_map(|i| i.result_id).all(|id| {
            let uses = ids[id as usize].uses;
            if id == entry { matches!(uses, 1 | 3) } else { uses == 0 }
        })
}

pub(super) fn compute(m: &mut Module, uint: Word, boolean: Word, allowed: &Allowed) {
    let bound = m.header.as_ref().unwrap().bound;
    // Same budget as the first roll plus one exit Phi. Its consumed use
    // counts and label offsets are never shared with this scan.
    if bound > 0x3f_ffff - (10 + 3 * MAX_CHANGES as Word) {
        return;
    }
    let blocks = &m.functions.last().unwrap().blocks;
    let mut last_loop = 0;
    let mut loops = 0;
    let mut possible = 0;
    for (n, b) in blocks.iter().enumerate() {
        if matches!(b.instructions.as_slice(), [.., i, _] if i.class.opcode == Op::LoopMerge) {
            last_loop = n;
            loops += 1;
        }
        if matches!(b.instructions.as_slice(), [load, eq, _, _] if load.class.opcode == Op::Load && eq.class.opcode == Op::IEqual)
        {
            possible += 1;
        }
    }
    if loops < MIN_COPIES || possible <= MIN_COPIES {
        return;
    }
    let mut ids = index(m, bound, uint);
    for (n, b) in blocks.iter().enumerate() {
        ids[b.label_id().unwrap() as usize].slot = n as u32;
    }
    // Only Function stores. Other memory is read in the same dynamic order,
    // with no extra reads on a failed guard or after the last success.
    for i in m.all_inst_iter() {
        let Some(id) = i.result_id else { continue };
        if let (Op::TypePointer, [O::StorageClass(sc), R(_)]) = (i.class.opcode, i.operands.as_slice()) {
            ids[id as usize].local = *sc == StorageClass::Function;
            ids[id as usize].readable = matches!(
                sc,
                StorageClass::Function | StorageClass::UniformConstant | StorageClass::PhysicalStorageBuffer
            );
        } else if let Some(ty) = i.result_type {
            ids[id as usize].local = ids[ty as usize].local;
            ids[id as usize].readable = ids[ty as usize].readable;
        }
    }
    // Ignore short nested selections that unwind inside the repeated prefix.
    // E labels must be disjoint from every candidate and retain their slots.
    let mut guards = Vec::new();
    let mut limit = blocks.len();
    for n in 1..blocks.len() {
        if n >= limit {
            break;
        }
        if let Some(e) = guard(blocks, n, &ids, uint, boolean) {
            if e > last_loop && e > n {
                guards.push(n);
                limit = limit.min(e);
                if n > last_loop {
                    break;
                }
            }
        }
    }
    if guards.len() > MIN_COPIES {
        if let Some(run) = find(blocks, &guards, &mut ids, allowed, true) {
            run.emit(m, &ids, uint, boolean);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rspirv::{
        binary::Assemble,
        dr::{self, Builder},
        spirv::*,
    };

    #[derive(Debug, Clone, Copy)]
    enum Case {
        Normal,
        BadGuard,
        BadChain,
        NamedExit,
        Escape,
        NonAffine,
        Precision,
        Barrier,
        SharedStore,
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
        let work = b.type_pointer(None, StorageClass::Workgroup, uint);
        let shared = b.variable(work, None, StorageClass::Workgroup, None);
        let yes = b.constant_true(boolean);
        let zero = b.constant_bit32(uint, 0);
        let one = b.constant_bit32(uint, 1);
        let flt = b.constant_bit32(float, 0);
        let entry = b.begin_function(void, None, FunctionControl::NONE, ty).unwrap();
        b.entry_point(ExecutionModel::GLCompute, entry, "main", []);
        b.execution_mode(entry, ExecutionMode::LocalSize, [1, 1, 1]);
        b.begin_block(None).unwrap();
        let reg = b.variable(ptr, None, StorageClass::Function, Some(zero));
        let g: Vec<_> = (0..=MIN_COPIES).map(|_| b.id()).collect();
        let e: Vec<_> = (0..=MIN_COPIES).map(|_| b.id()).collect();
        let end = b.id();
        let mut saved = zero;
        b.branch(g[0]).unwrap();
        for n in 0..=MIN_COPIES {
            let middle = n == MIN_COPIES / 2;
            let body = b.id();
            b.begin_block(Some(g[n])).unwrap();
            let value = b.load(uint, None, reg, None, []).unwrap();
            if middle {
                saved = value;
            }
            let extra = u32::from(middle && matches!(case, Case::NonAffine));
            let expected = b.constant_bit32(uint, 7 * n as u32 + extra);
            let eq = b.i_equal(boolean, None, value, expected).unwrap();
            b.selection_merge(e[n], SelectionControl::NONE).unwrap();
            b.branch_conditional(
                if middle && matches!(case, Case::BadGuard) { yes } else { eq },
                body,
                e[n],
                [],
            )
            .unwrap();
            b.begin_block(Some(body)).unwrap();
            if n == MIN_COPIES {
                if matches!(case, Case::Escape) {
                    b.store(reg, saved, None, []).unwrap();
                }
                b.branch(e[n]).unwrap();
                break;
            }
            let (head, inner, cont, done, then) = (b.id(), b.id(), b.id(), b.id(), b.id());
            b.branch(head).unwrap();
            b.begin_block(Some(head)).unwrap();
            b.loop_merge(done, cont, LoopControl::NONE, []).unwrap();
            b.branch(inner).unwrap();
            b.begin_block(Some(inner)).unwrap();
            b.branch_conditional(yes, done, cont, []).unwrap();
            b.begin_block(Some(cont)).unwrap();
            b.branch(head).unwrap();
            b.begin_block(Some(done)).unwrap();
            let mut v = value;
            for _ in 0..MIN_BODY {
                v = b.i_add(uint, None, v, one).unwrap();
            }
            let sum = b.f_add(float, None, flt, flt).unwrap();
            if !middle || !matches!(case, Case::Precision) {
                b.decorate(sum, Decoration::NoContraction, []);
            }
            if matches!(case, Case::Barrier) {
                let wg = b.constant_bit32(uint, Scope::Workgroup as u32);
                let mem = b.constant_bit32(
                    uint,
                    (MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits(),
                );
                b.control_barrier(wg, wg, mem).unwrap();
            }
            b.selection_merge(g[n + 1], SelectionControl::NONE).unwrap();
            b.branch_conditional(yes, then, g[n + 1], []).unwrap();
            b.begin_block(Some(then)).unwrap();
            let next = b.constant_bit32(uint, 7 * (n as u32 + 1));
            b.store(if matches!(case, Case::SharedStore) { shared } else { reg }, next, None, [])
                .unwrap();
            b.branch(g[n + 1]).unwrap();
        }
        for n in (0..=MIN_COPIES).rev() {
            b.begin_block(Some(e[n])).unwrap();
            b.branch(if n == 0 || (n == 3 && matches!(case, Case::BadChain)) {
                end
            } else {
                e[n - 1]
            })
            .unwrap();
        }
        if matches!(case, Case::NamedExit) {
            b.name(e[3], "keep");
        }
        b.begin_block(Some(end)).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        let mut m = b.module();
        if !matches!(case, Case::Small) {
            m.header.as_mut().unwrap().bound = MIN_IDS;
        }
        (m, entry, uint, boolean)
    }

    #[test]
    fn nested_guard_exits_only_on_failure_or_exact_trip_count() {
        let (mut m, entry, uint, boolean) = fixture(Case::Normal);
        let original = &m.functions[0].blocks;
        let unwind = merge(&original[1]);
        let suffix = original
            .iter()
            .rev()
            .find(|b| b.instructions.len() == 4 && b.instructions[0].class.opcode == Op::Load)
            .unwrap()
            .clone();
        super::super::compute(&mut m, entry, uint, boolean, 0, [None; 3]);
        let m = dr::load_words(&m.assemble()).unwrap();
        let blocks = &m.functions[0].blocks;
        let by_id = |id| blocks.iter().find(|b| b.label_id() == Some(id)).unwrap();
        let head = blocks[2].label_id().unwrap();
        assert!(branch(&blocks[1], head));
        let h = &blocks[2].instructions;
        assert_eq!(
            h.iter().map(|i| i.class.opcode).collect::<Vec<_>>(),
            [
                Op::Phi,
                Op::Phi,
                Op::Phi,
                Op::Load,
                Op::IEqual,
                Op::LoopMerge,
                Op::BranchConditional
            ]
        );
        assert_eq!(h[4].operands, [R(h[3].result_id.unwrap()), R(h[1].result_id.unwrap())]);
        let eq = h[4].result_id.unwrap();
        let exit = h[5].operands[0].unwrap_id_ref();
        let latch = h[5].operands[1].unwrap_id_ref();
        assert_eq!(h[6].operands, [R(eq), R(blocks[3].label_id().unwrap()), R(exit)]);
        let l = &by_id(latch).instructions;
        let done = l[3].result_id.unwrap();
        assert_eq!(l[3].class.opcode, Op::IEqual);
        assert_eq!(l[3].operands[0], R(l[0].result_id.unwrap()));
        let limit = l[3].operands[1].unwrap_id_ref();
        assert!(
            m.types_global_values
                .iter()
                .any(|i| i.result_id == Some(limit) && i.operands == [O::LiteralBit32(MIN_COPIES as Word)])
        );
        assert_eq!(l[4].operands, [R(done), R(exit), R(head)]);
        let x = &by_id(exit).instructions;
        assert_eq!(x[0].operands, [R(eq), R(head), R(done), R(latch)]);
        assert_eq!(x[1].operands[0], R(unwind));
        assert_eq!(
            x[2].operands,
            [R(x[0].result_id.unwrap()), R(suffix.label_id().unwrap()), R(unwind)]
        );
        assert_eq!(by_id(suffix.label_id().unwrap()).instructions, suffix.instructions);
        assert!(branch(by_id(merge(&suffix)), unwind));
        assert_eq!(m.annotations.len(), 1);
        let defs: std::collections::BTreeSet<_> = m.all_inst_iter().filter_map(|i| i.result_id).collect();
        assert!(
            m.all_inst_iter()
                .flat_map(|i| &i.operands)
                .filter_map(reference)
                .all(|id| defs.contains(&id))
        );
    }

    #[test]
    fn reject_incomplete_or_unsafe_guard_chains_byte_for_byte() {
        for case in [
            Case::BadGuard,
            Case::BadChain,
            Case::NamedExit,
            Case::Escape,
            Case::NonAffine,
            Case::Precision,
            Case::Barrier,
            Case::SharedStore,
            Case::Small,
        ] {
            let (mut m, entry, uint, boolean) = fixture(case);
            let before = m.assemble();
            super::super::compute(&mut m, entry, uint, boolean, 0, [None; 3]);
            assert!(before == m.assemble(), "{case:?}");
        }
    }
}
