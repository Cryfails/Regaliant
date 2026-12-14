//! Private, post-roll compute trial. Input is always sealed translated SPIR-V.
use super::{ComputeProgram, ids_used, load_exact, run_pair};
use O::{IdRef as R, LiteralBit32 as U};
use rspirv::{
    binary::Assemble,
    dr::{Function, Instruction as I, Module, Operand as O},
    spirv::{ExecutionModel, Op, StorageClass, Word},
};
use std::{collections::BTreeMap, path::PathBuf, time::Instant};

struct Graph {
    pred: Vec<Vec<usize>>,
    order: Vec<usize>,
    idom: Vec<usize>,
    frontier: Vec<Vec<usize>>,
}

fn graph(f: &Function) -> Option<Graph> {
    let n = f.blocks.len();
    if !(1..=8192).contains(&n) {
        return None;
    }
    let mut labels = BTreeMap::new();
    for (b, block) in f.blocks.iter().enumerate() {
        if labels.insert(block.label_id()?, b).is_some() {
            return None;
        }
    }
    let mut pred = vec![vec![]; n];
    let mut succ = vec![vec![]; n];
    for (b, block) in f.blocks.iter().enumerate() {
        let mut edge = |id: Word| -> Option<()> {
            let next = *labels.get(&id)?;
            if next == 0 || succ[b].contains(&next) {
                return None;
            }
            succ[b].push(next);
            pred[next].push(b);
            Some(())
        };
        let term = block.instructions.last()?;
        match (term.class.opcode, term.operands.as_slice()) {
            (Op::Branch, [R(to)]) => edge(*to)?,
            (Op::BranchConditional, [R(_), R(t), R(e)]) => {
                edge(*t)?;
                edge(*e)?;
            }
            (Op::Switch, [R(_), R(d), cases @ ..]) => {
                edge(*d)?;
                for pair in cases.chunks(2) {
                    let [U(_), R(to)] = pair else { return None };
                    edge(*to)?;
                }
            }
            (Op::Return, []) => (),
            _ => return None,
        }
    }
    let mut stack = vec![(0, false)];
    let mut seen = vec![false; n];
    let mut order = vec![];
    while let Some((b, done)) = stack.pop() {
        if done {
            order.push(b);
        } else if !seen[b] {
            seen[b] = true;
            stack.push((b, true));
            stack.extend(succ[b].iter().map(|&next| (next, false)));
        }
    }
    if order.len() != n {
        return None;
    }
    order.reverse();
    let mut rank = vec![0; n];
    for (i, &b) in order.iter().enumerate() {
        rank[b] = i;
    }
    let mut idom = vec![n; n];
    idom[0] = 0;
    loop {
        let mut changed = false;
        for &b in &order[1..] {
            let mut candidates = pred[b].iter().copied().filter(|&p| idom[p] != n);
            let mut a = candidates.next()?;
            for mut p in candidates {
                while a != p {
                    if rank[a] > rank[p] {
                        a = idom[a]
                    } else {
                        p = idom[p]
                    }
                }
            }
            if rank[a] >= rank[b] {
                return None;
            }
            if idom[b] != a {
                changed = true;
                idom[b] = a;
            }
        }
        if !changed {
            break;
        }
    }
    let mut frontier = vec![vec![]; n];
    for (join, incoming) in pred.iter().enumerate().filter(|(_, p)| p.len() > 1) {
        for &p in incoming {
            let mut b = p;
            while b != idom[join] {
                frontier[b].push(join);
                b = idom[b];
            }
        }
    }
    Some(Graph {
        pred,
        order,
        idom,
        frontier,
    })
}

fn defs(m: &Module) -> Option<Vec<Option<&I>>> {
    let bound = m.header.as_ref()?.bound as usize;
    if !(2..=0x3f_ffff).contains(&bound) {
        return None;
    }
    let mut defs = vec![None; bound];
    for i in m.all_inst_iter() {
        if let Some(id) = i.result_id {
            if id == 0 || defs.get_mut(id as usize)?.replace(i).is_some() {
                return None;
            }
        }
    }
    m.all_inst_iter()
        .flat_map(ids_used)
        .all(|id| defs.get(id as usize).is_some_and(Option::is_some))
        .then_some(defs)
}

#[derive(Clone, Copy)]
struct Access {
    block: usize,
    load: bool,
    value: Word,
}

struct Cells {
    uint: Word,
    initial: Vec<Word>,
    uses: BTreeMap<Word, Vec<Access>>,
    loads: usize,
    stores: usize,
}

fn cells(m: &Module) -> Option<Cells> {
    let [ep] = m.entry_points.as_slice() else {
        return None;
    };
    let [
        O::ExecutionModel(ExecutionModel::GLCompute),
        R(entry),
        O::LiteralString(name),
        ..,
    ] = ep.operands.as_slice()
    else {
        return None;
    };
    let (f, helpers) = m.functions.split_last()?;
    if name != "main" || f.def_id() != Some(*entry) || !f.parameters.is_empty() {
        return None;
    }
    let d = defs(m)?;
    let uint = m
        .types_global_values
        .iter()
        .find(|i| i.class.opcode == Op::TypeInt && i.operands == [U(32), U(0)])?
        .result_id?;
    let function = O::StorageClass(StorageClass::Function);
    let mut protected = vec![false; d.len()];
    for id in m
        .global_inst_iter()
        .chain(helpers.iter().flat_map(|h| h.all_inst_iter()))
        .flat_map(ids_used)
    {
        protected[id as usize] = true;
    }
    let mut decorated = vec![false; d.len()];
    for id in m.annotations.iter().flat_map(ids_used) {
        decorated[id as usize] = true;
    }
    let mut initial = vec![0; d.len()];
    for i in f
        .blocks
        .first()?
        .instructions
        .iter()
        .take_while(|i| i.class.opcode == Op::Variable)
    {
        let [storage, R(init)] = i.operands.as_slice() else {
            continue;
        };
        let ty = i.result_type?;
        let ptr = d[ty as usize]?;
        let init_def = d[*init as usize]?;
        if *storage == function
            && ptr.class.opcode == Op::TypePointer
            && ptr.operands == [function.clone(), R(uint)]
            && init_def.class.opcode == Op::Constant
            && init_def.result_type == Some(uint)
            && init_def.operands == [U(0)]
        {
            let id = i.result_id? as usize;
            if protected[id]
                || decorated[ty as usize]
                || decorated[uint as usize]
                || decorated[*init as usize]
            {
                return None;
            }
            initial[id] = *init;
        }
    }
    let mut uses = BTreeMap::<Word, Vec<Access>>::new();
    let (mut loads, mut stores) = (0, 0);
    let mut removed = vec![false; d.len()];
    for (block, b) in f.blocks.iter().enumerate() {
        for i in &b.instructions {
            for id in ids_used(i).filter(|&id| initial[id as usize] != 0) {
                let (load, value) = match (i.class.opcode, i.operands.as_slice()) {
                    (Op::Load, [R(p)]) if *p == id && i.result_type == Some(uint) => {
                        let v = i.result_id?;
                        if protected[v as usize] {
                            return None;
                        }
                        removed[v as usize] = true;
                        loads += 1;
                        (true, v)
                    }
                    (Op::Store, [R(p), R(v)])
                        if *p == id
                            && d[*v as usize]?.result_type == Some(uint)
                            && !decorated[*v as usize]
                            && d[*v as usize]?.class.opcode != Op::Undef =>
                    {
                        stores += 1;
                        (false, *v)
                    }
                    _ => return None,
                };
                uses.entry(id)
                    .or_default()
                    .push(Access { block, load, value });
            }
        }
    }
    for i in f.all_inst_iter() {
        if i.result_type.is_some_and(|id| removed[id as usize]) {
            return None;
        }
        for op in &i.operands {
            match op {
                O::IdScope(v) | O::IdMemorySemantics(v) if removed[*v as usize] => return None,
                R(v) if removed[*v as usize] && i.class.opcode == Op::Phi => return None,
                _ => (),
            }
        }
    }
    Some(Cells {
        uint,
        initial,
        uses,
        loads,
        stores,
    })
}

struct Phi {
    cell: Word,
    id: Word,
    incoming: Vec<Word>,
}

struct Plan {
    aliases: Vec<Word>,
    phis: Vec<Vec<Phi>>,
    bound: Word,
    saved: usize,
}

fn plan(c: &Cells, g: &Graph) -> Option<Plan> {
    let n = g.pred.len();
    let mut aliases = vec![0; c.initial.len()];
    let mut phis: Vec<Vec<Phi>> = (0..n).map(|_| vec![]).collect();
    let mut bound = aliases.len() as Word;
    let mut saved = c.uses.len() * 5 + c.loads * 4 + c.stores * 3;
    for (&cell, accesses) in &c.uses {
        let mut last = vec![0; n];
        let mut live = vec![false; n];
        let mut work = vec![];
        let mut defs = vec![];
        for &Access {
            block: b,
            load,
            value,
        } in accesses
        {
            if load {
                if last[b] == 0 && !live[b] {
                    live[b] = true;
                    work.push(b);
                }
                aliases[value as usize] = last[b];
            } else {
                if last[b] == 0 {
                    defs.push(b);
                }
                last[b] = value;
            }
        }
        while let Some(b) = work.pop() {
            for &p in &g.pred[b] {
                if last[p] == 0 && !live[p] {
                    live[p] = true;
                    work.push(p);
                }
            }
        }
        // Prune the iterated dominance frontier with live-in bits. Allocate
        // every result before resolving any incoming edge, including backedges.
        let mut entry = vec![0; n];
        entry[0] = c.initial[cell as usize];
        let mut joins = vec![];
        while let Some(b) = defs.pop() {
            for &join in &g.frontier[b] {
                if live[join] && entry[join] == 0 {
                    saved = saved.checked_sub(3 + 2 * g.pred[join].len())?;
                    entry[join] = bound;
                    bound += 1;
                    joins.push(join);
                    defs.push(join);
                }
            }
        }
        for &b in &g.order {
            if entry[b] == 0 {
                entry[b] = last[g.idom[b]];
            }
            if last[b] == 0 {
                last[b] = entry[b];
            }
        }
        for &a in accesses {
            if a.load && aliases[a.value as usize] == 0 {
                aliases[a.value as usize] = entry[a.block];
            }
        }
        for b in joins {
            phis[b].push(Phi {
                cell,
                id: entry[b],
                incoming: g.pred[b].iter().map(|&p| last[p]).collect(),
            });
        }
    }
    let count = bound as usize - aliases.len();
    if bound > 0x3f_ffff || count * 2 > c.loads + c.stores || saved < 1024 {
        return None;
    }
    // A store can copy another promoted load. Collapse those chains only
    // after all cells have a mapping. A real loop cycle stops at a phi.
    for i in 0..aliases.len() {
        let mut v = aliases[i];
        for _ in 0..=c.loads {
            let next = aliases.get(v as usize).copied().unwrap_or(0);
            if next == 0 {
                break;
            }
            v = next;
        }
        if aliases.get(v as usize).is_some_and(|&next| next != 0) {
            return None;
        }
        aliases[i] = v;
    }
    Some(Plan {
        aliases,
        phis,
        bound,
        saved,
    })
}

fn value(plan: &Plan, id: Word) -> Word {
    match plan.aliases.get(id as usize) {
        Some(&v) if v != 0 => v,
        _ => id,
    }
}

fn cut(c: &Cells, i: &I) -> bool {
    let id = match (i.class.opcode, i.operands.as_slice()) {
        (Op::Variable, _) => i.result_id,
        (Op::Store | Op::Load, [R(id), ..]) => Some(*id),
        _ => None,
    };
    id.is_some_and(|v| c.uses.contains_key(&v))
}

fn rewrite(m: &mut Module, c: &Cells, p: &Plan, g: &Graph) {
    m.header.as_mut().unwrap().bound = p.bound;
    let f = m.functions.last_mut().unwrap();
    let labels: Vec<_> = f.blocks.iter().map(|b| b.label_id().unwrap()).collect();
    for (b, block) in f.blocks.iter_mut().enumerate() {
        block.instructions.retain_mut(|i| {
            if cut(c, i) {
                return false;
            }
            for operand in &mut i.operands {
                if let R(id) = operand {
                    *id = value(p, *id);
                }
            }
            true
        });
        let added = p.phis[b].iter().map(|phi| {
            let args = phi
                .incoming
                .iter()
                .zip(&g.pred[b])
                .flat_map(|(&v, &pred)| [R(value(p, v)), R(labels[pred])])
                .collect();
            I::new(Op::Phi, Some(c.uint), Some(phi.id), args)
        });
        block.instructions.splice(0..0, added);
    }
}

// Verify each demand by walking *all* predecessors backwards to the nearest
// store, initializer or explicit phi. This uses neither dominance frontiers
// nor the pass's computed block exit values.
fn verify(old: &Module, new: &Module, c: &Cells, p: &Plan, g: &Graph) -> Option<()> {
    let mut header = old.header.clone()?;
    header.bound = p.bound;
    if new.header.as_ref() != Some(&header) || !old.global_inst_iter().eq(new.global_inst_iter()) {
        return None;
    }
    let (f, helpers) = old.functions.split_last()?;
    let (out, other) = new.functions.split_last()?;
    if helpers.len() != other.len()
        || helpers
            .iter()
            .zip(other)
            .any(|(a, b)| !a.all_inst_iter().eq(b.all_inst_iter()))
        || f.def != out.def
        || f.end != out.end
        || f.parameters != out.parameters
        || f.blocks.len() != out.blocks.len()
    {
        return None;
    }
    let types = defs(new)?;
    let n = g.pred.len();
    let mut locations = vec![None; types.len()];
    for (b, block) in out.blocks.iter().enumerate() {
        for (at, i) in block.instructions.iter().enumerate() {
            if let Some(id) = i.result_id {
                locations[id as usize] = Some((b, at));
            }
        }
    }
    let available = |v: Word, mut b: usize, at: usize| -> Option<()> {
        let i = types.get(v as usize).copied().flatten()?;
        if i.result_type != Some(c.uint) {
            return None;
        }
        match locations[v as usize] {
            None => matches!(i.class.opcode, Op::Constant | Op::ConstantNull).then_some(()),
            Some((def, index)) if def == b => (index < at).then_some(()),
            Some((def, _)) => {
                while b != 0 && b != def {
                    b = g.idom[b];
                }
                (b == def).then_some(())
            }
        }
    };
    // Check exact instruction order and operand positions in the assembled result.
    for (b, (a, z)) in f.blocks.iter().zip(&out.blocks).enumerate() {
        if a.label != z.label {
            return None;
        }
        let mut cursor = z.instructions.iter().enumerate();
        for phi in &p.phis[b] {
            let (_, added) = cursor.next()?;
            if added.result_id != Some(phi.id)
                || added.result_type != Some(c.uint)
                || added.class.opcode != Op::Phi
                || added.operands.len() != 2 * g.pred[b].len()
            {
                return None;
            }
            for (pair, &prev) in added.operands.chunks_exact(2).zip(&g.pred[b]) {
                let [R(v), R(label)] = pair else { return None };
                if *label != f.blocks[prev].label_id()? {
                    return None;
                }
                available(*v, prev, out.blocks[prev].instructions.len())?;
            }
        }
        for i in &a.instructions {
            if cut(c, i) {
                continue;
            }
            let (at, j) = cursor.next()?;
            if i.class.opcode != j.class.opcode
                || i.result_type != j.result_type
                || i.result_id != j.result_id
                || i.operands.len() != j.operands.len()
            {
                return None;
            }
            for (before, after) in i.operands.iter().zip(&j.operands) {
                match before {
                    R(v) if p.aliases[*v as usize] != 0 => {
                        let next = p.aliases[*v as usize];
                        if *after != R(next) {
                            return None;
                        }
                        available(next, b, at)?;
                    }
                    _ if before != after => return None,
                    _ => (),
                }
            }
        }
        if cursor.next().is_some() {
            return None;
        }
    }
    for (&cell, accesses) in &c.uses {
        let mut last = vec![0; n];
        let mut entry = vec![0; n];
        entry[0] = c.initial[cell as usize];
        let mut pending = Vec::new();
        for (b, phis) in p.phis.iter().enumerate() {
            for phi in phis.iter().filter(|phi| phi.cell == cell) {
                if entry[b] != 0 {
                    return None;
                }
                entry[b] = phi.id;
                let actual = types[phi.id as usize]?;
                for (pair, &prev) in actual.operands.chunks_exact(2).zip(&g.pred[b]) {
                    let R(v) = pair[0] else { return None };
                    pending.push((prev, v));
                }
            }
        }
        let mut required = vec![0; n];
        let mut require = |b: usize, v: Word, work: &mut Vec<(usize, Word)>| -> Option<()> {
            if entry[b] != 0 {
                return (entry[b] == v).then_some(());
            }
            if required[b] != 0 {
                return (required[b] == v).then_some(());
            }
            required[b] = v;
            work.extend(g.pred[b].iter().map(|&pred| (pred, v)));
            Some(())
        };
        for &a in accesses {
            if a.load {
                let v = p.aliases[a.value as usize];
                if v == 0 {
                    return None;
                }
                if last[a.block] != 0 {
                    if last[a.block] != v {
                        return None;
                    }
                } else {
                    require(a.block, v, &mut pending)?;
                }
            } else {
                last[a.block] = value(p, a.value);
            }
        }
        while let Some((b, v)) = pending.pop() {
            if last[b] != 0 {
                if last[b] != v {
                    return None;
                }
            } else {
                require(b, v, &mut pending)?;
            }
        }
    }
    Some(())
}

fn candidate(words: &[Word], change: bool, key: u64) -> Vec<Word> {
    let (len, counts) = match key {
        0xfdb19ce585279c0c => (19633, None),
        0x097d4d23b7ada540 => (461763, None),
        0x54ebb450a323e674 => (76464, Some((18, 507, 192, 64, 2212))),
        0x6cfe7a9d99f906ce => (73464, Some((88, 612, 501, 109, 3628))),
        0x88b0cc7c546e0b91 => (232721, Some((82, 3451, 2135, 1105, 12732))),
        _ => panic!("unexpected SSA fixture"),
    };
    assert_eq!((words.len(), change), (len, counts.is_some()));
    let start = Instant::now();
    let old = load_exact(words);
    let mut updated = old.clone();
    let edit = Instant::now();
    let c = cells(&old).expect("non-plain scalar reference");
    if len < 32768 || c.uses.len() < 8 {
        assert!(!change);
        assert_eq!(c.uses.len(), if len < 32768 { 41 } else { 1 });
        let pass = edit.elapsed().as_micros();
        let new = updated.assemble();
        assert_eq!(new, words);
        println!(
            "SSA_DELTA {key:016x} cells=0 loads=0 stores=0 phis=0 removed=0 pass_us={pass} proof_us={}",
            start.elapsed().as_micros() - pass
        );
        return new;
    }
    let g = graph(old.functions.last().unwrap()).expect("unsupported CFG");
    let p = plan(&c, &g).expect("no profitable promotion");
    let count = p.bound as usize - p.aliases.len();
    assert_eq!(
        counts,
        Some((c.uses.len(), c.loads, c.stores, count, p.saved))
    );
    rewrite(&mut updated, &c, &p, &g);
    let pass = edit.elapsed().as_micros();
    let new = updated.assemble();
    drop(updated);
    assert_eq!(words.len() - new.len(), p.saved);
    let checked = load_exact(&new);
    verify(&old, &checked, &c, &p, &g).expect("SSA delta verification");
    println!(
        "SSA_DELTA {key:016x} cells={} loads={} stores={} phis={count} removed={} pass_us={pass} proof_us={}",
        c.uses.len(),
        c.loads,
        c.stores,
        p.saved,
        start.elapsed().as_micros() - pass
    );
    new
}

use super::super::super as store;

#[test]
#[ignore = "requires a verified pm10n record and module, CPU only"]
fn check_pruned_ssa_offline() {
    let path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let key = u64::from_str_radix(&std::env::var("DS_PAIR_KEY").unwrap(), 16).unwrap();
    let program = ComputeProgram::read(&path("DS_PAIR_PROGRAM")).unwrap();
    assert_eq!(key, program.id());
    let bytes = store::read_limited(&path("DS_PAIR_ORIGINAL"), store::MAX_BINARY_BYTES).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    assert_eq!(store::checksum(&bytes), program.cs.spirv_hash);
    let words: Vec<Word> = bytes
        .chunks_exact(4)
        .map(|w| Word::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let change = !matches!(key, 0xfdb19ce585279c0c | 0x097d4d23b7ada540);
    let new = candidate(&words, change, key);
    assert_eq!(change, new != words);
    if key != 0x6cfe7a9d99f906ce {
        return;
    }
    let mut old = load_exact(&words);
    let c = cells(&old).unwrap();
    let g = graph(old.functions.last().unwrap()).unwrap();
    let p = plan(&c, &g).unwrap();
    let mut out = load_exact(&new);
    let b = p.phis.iter().position(|v| !v.is_empty()).unwrap();
    let args = &mut out.functions.last_mut().unwrap().blocks[b].instructions[0].operands;
    args.swap(1, 3);
    assert!(verify(&old, &out, &c, &p, &g).is_none());
    let mut bad = load_exact(&new);
    let zero = c.initial[p.phis[b][0].cell as usize];
    let first = old.header.as_ref().unwrap().bound;
    let source = bad
        .functions
        .last_mut()
        .unwrap()
        .all_inst_iter_mut()
        .filter(|i| i.class.opcode == Op::Phi && i.result_id.is_some_and(|v| v >= first))
        .flat_map(|i| i.operands.iter_mut().step_by(2))
        .find(|v| **v != R(zero))
        .unwrap();
    *source = R(zero);
    assert!(verify(&old, &bad, &c, &p, &g).is_none());
    let cell = *c.uses.keys().next().unwrap();
    let mut escape = old.clone();
    escape.functions.last_mut().unwrap().blocks[0]
        .instructions
        .push(I::new(Op::CopyObject, None, None, vec![R(cell)]));
    assert!(cells(&escape).is_none());
    let mut annotation = old.clone();
    annotation.debug_names.push(I::new(
        Op::Name,
        None,
        None,
        vec![R(cell), O::LiteralString("p".into())],
    ));
    assert!(cells(&annotation).is_none());
    let mut flags = old.clone();
    let load = flags
        .functions
        .last_mut()
        .unwrap()
        .all_inst_iter_mut()
        .find(|i| {
            i.class.opcode == Op::Load && i.result_id.is_some_and(|v| p.aliases[v as usize] != 0)
        })
        .unwrap();
    load.operands
        .push(O::MemoryAccess(rspirv::spirv::MemoryAccess::VOLATILE));
    assert!(cells(&flags).is_none());
    let f = old.functions.last_mut().unwrap();
    *f.blocks[0].instructions.last_mut().unwrap() = I::new(Op::Return, None, None, vec![]);
    assert!(graph(f).is_none());
}

#[test]
#[ignore = "requires verified pm10n compute inputs and a shader object device"]
fn measure_pruned_ssa_in_memory() {
    run_pair(candidate);
}
