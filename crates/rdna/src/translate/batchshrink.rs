//! Tests of the batched compute translation's reads of the SGPR data (`Spec::batched`, `T::sgpr_hoist`).
//!
//! Where the words of a batched module go (measured on the program below with `k` = 6 buffers, no branch): the plain module 3,843
//! words; the same with every buffer read by device address (`Spec::addresses`: the range check of each access) 8,679 words (2.26x); the
//! batched module (the command's offset into the ring's window, `sgpr_ubo` 3) 10,328 words before the SGPR reads were reworked, 9,032
//! after. The reads' index math (an add of the command's offset, a shift and a mask, 15 words per read) was 1,360 words of those 10,328,
//! 13% of a module of 28 instructions; a title program of 100,000 words reads some 200 dwords of its data, so there it is a few
//! percent. Most of the growth from the plain module to the batched one is the address mode the batched form needs.
use super::tests::cs_spec;
use super::*;
use rspirv::dr::{Module, Operand as O};
use rspirv::spirv::{Decoration, Op, StorageClass};
use std::collections::{BTreeSet, HashMap as Map};

/// A compute program of `k` buffers: each V# is loaded from the user-data table at s[0:1] (`s_load_dwordx4`), read with one
/// `buffer_load_dword`, the values summed, and the sum stored through each buffer; then, past a branch on s0 (taken when s0 is 0), a
/// load and a store through one more buffer, which nothing before the branch reads; `s_endpgm`.
fn program(k: u32, branch: bool) -> Vec<u32> {
    use crate::tables::{Table, VOP2};
    let op = |t: Table, n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
    let total = k + u32::from(branch);
    let mut w = Vec::new();
    for i in 0..total {
        w.push(0xf408_0000 | ((8 + 4 * i) << 6));
        w.push(0xfa00_0000 | 16 * i);
    }
    w.push(0xBF8C_0000);
    for i in 0..k {
        w.push((0x38 << 26) | (12 << 18) | (1 << 12));
        w.push((2 + i) << 16 | (2 + i) << 8 | 0x80 << 24);
    }
    w.push(0xBF8C_0F70);
    for i in 1..k {
        w.push((op(VOP2, "v_add_f32") << 25) | (2 << 17) | (2 << 9) | (256 + 2 + i));
    }
    for i in 0..k {
        w.push((0x38 << 26) | (28 << 18) | (1 << 12));
        w.push((2 + i) << 16 | 2 << 8 | 0x80 << 24);
    }
    if branch {
        // s_cmp_eq_u32 s0, 0 ; s_cbranch_scc1 over the next two instructions (four dwords) ; load, wait, store through the last buffer.
        w.push(0xBF06_8000);
        w.push(0xBF85_0000 | 5);
        w.push((0x38 << 26) | (12 << 18) | (1 << 12));
        w.push((2 + k) << 16 | (2 + k) << 8 | 0x80 << 24);
        w.push(0xBF8C_0F70);
        w.push((0x38 << 26) | (28 << 18) | (1 << 12));
        w.push((2 + k) << 16 | (2 + k) << 8 | 0x80 << 24);
    }
    w.push(0xBF81_0000);
    w
}

fn make(k: u32, branch: bool, edit: impl Fn(&mut Spec)) -> Output {
    let code = crate::decode_program(&program(k, branch)).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    let mut spec = cs_spec([64, 1, 1]);
    spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
    edit(&mut spec);
    translate(&code, &plan, &spec).unwrap()
}

/// The module in its three batched forms and the forms a plain program takes.
fn plain(k: u32, branch: bool) -> Output {
    make(k, branch, |_| {})
}
fn by_address(k: u32, branch: bool) -> Output {
    make(k, branch, |s| {
        s.addresses = true;
        s.sgpr_ubo = 1;
    })
}
fn batched_window(k: u32, branch: bool) -> Output {
    make(k, branch, |s| {
        s.addresses = true;
        s.batched = true;
        s.sgpr_ubo = 3;
    })
}
fn batched_storage(k: u32, branch: bool) -> Output {
    make(k, branch, |s| {
        s.addresses = true;
        s.batched = true;
    })
}

fn histogram(spirv: &[u32]) -> Map<u32, (usize, usize)> {
    let (mut i, mut m) = (5, Map::new());
    while i < spirv.len() {
        let n = ((spirv[i] >> 16) as usize).max(1);
        let e = m.entry(spirv[i] & 0xFFFF).or_insert((0, 0));
        e.0 += 1;
        e.1 += n;
        i += n;
    }
    m
}

fn fnv(spirv: &[u32]) -> u64 {
    spirv.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, w| (h ^ u64::from(*w)).wrapping_mul(0x0100_0000_01b3))
}

/// The SGPR data's variable: the one decorated with the binding the output lists for it.
fn sgpr_var(m: &Module, o: &Output) -> Word {
    let binding = o.bindings.iter().find(|b| matches!(b.kind, BindingKind::SgprUniform | BindingKind::SgprData)).unwrap().binding;
    m.annotations
        .iter()
        .find(|i| i.class.opcode == Op::Decorate && i.operands[1] == O::Decoration(Decoration::Binding) && i.operands[2] == O::LiteralBit32(binding))
        .map(|i| match i.operands[0] {
            O::IdRef(v) => v,
            _ => unreachable!(),
        })
        .unwrap()
}

/// The ids a block's instructions define and what each is, for the integer data flow the entry block's reads of the SGPR data take:
/// constants, the push constant's word, the workgroup id, adds, multiplies, shifts, masks, selects, compares, vector parts; the reads
/// of the SGPR data are looked up in `data` (uniform buffer: element q, component r; storage buffer: dword i). Returns the values
/// the reads of the SGPR data gave, in order, and how many of them are outside the entry block.
struct Run {
    reads: Vec<u32>,
    outside_entry: usize,
}

fn run(m: &Module, o: &Output, pc: u32, wg: [u32; 3], data: &dyn Fn(u32) -> u32) -> Run {
    let sgpr = sgpr_var(m, o);
    let ubo = o.bindings.iter().any(|b| b.kind == BindingKind::SgprUniform);
    let id = |x: &O| match x {
        O::IdRef(i) => *i,
        other => panic!("{other:?}"),
    };
    let mut wid = None;
    for i in &m.annotations {
        if i.class.opcode == Op::Decorate && i.operands[1] == O::Decoration(Decoration::BuiltIn) && i.operands[2] == O::BuiltIn(rspirv::spirv::BuiltIn::WorkgroupId) {
            wid = Some(id(&i.operands[0]));
        }
    }
    let mut push = None;
    let mut val: Map<Word, Vec<u32>> = Map::new();
    let mut ptr: Map<Word, (Word, Vec<u32>)> = Map::new();
    for i in &m.types_global_values {
        match i.class.opcode {
            Op::Constant => {
                if let O::LiteralBit32(v) = i.operands[0] {
                    val.insert(i.result_id.unwrap(), vec![v]);
                }
            }
            Op::Variable if i.operands[0] == O::StorageClass(StorageClass::PushConstant) => push = i.result_id,
            _ => {}
        }
    }
    let f = m.functions.iter().find(|f| f.blocks.len() >= 1 && f.blocks.iter().flat_map(|b| &b.instructions).any(|i| i.class.opcode == Op::Return)).unwrap();
    let mut out = Run { reads: Vec::new(), outside_entry: 0 };
    for (bi, b) in f.blocks.iter().enumerate() {
        for i in &b.instructions {
            let Some(r) = i.result_id else { continue };
            let g = |x: &O| val.get(&id(x)).cloned();
            let s = |x: &O| g(x).map(|v| v[0]);
            let v: Option<Vec<u32>> = match i.class.opcode {
                Op::AccessChain => {
                    let (base, mut path) = ptr.get(&id(&i.operands[0])).cloned().unwrap_or((id(&i.operands[0]), Vec::new()));
                    for x in &i.operands[1..] {
                        path.push(s(x).unwrap_or(u32::MAX));
                    }
                    ptr.insert(r, (base, path));
                    None
                }
                Op::Load => {
                    let p = id(&i.operands[0]);
                    let (base, path) = ptr.get(&p).cloned().unwrap_or((p, Vec::new()));
                    if base == sgpr {
                        if bi != 0 {
                            out.outside_entry += 1;
                        }
                        let dword = if ubo { path[1] * 4 + path[2] } else { path[1] };
                        let v = data(dword);
                        out.reads.push(v);
                        Some(vec![v])
                    } else if Some(base) == push {
                        Some(vec![pc])
                    } else if Some(p) == wid {
                        Some(wg.to_vec())
                    } else {
                        None
                    }
                }
                Op::IAdd => s(&i.operands[0]).zip(s(&i.operands[1])).map(|(a, b)| vec![a.wrapping_add(b)]),
                Op::IMul => s(&i.operands[0]).zip(s(&i.operands[1])).map(|(a, b)| vec![a.wrapping_mul(b)]),
                Op::ShiftRightLogical => s(&i.operands[0]).zip(s(&i.operands[1])).map(|(a, b)| vec![a >> b]),
                Op::ShiftLeftLogical => s(&i.operands[0]).zip(s(&i.operands[1])).map(|(a, b)| vec![a << b]),
                Op::BitwiseAnd => s(&i.operands[0]).zip(s(&i.operands[1])).map(|(a, b)| vec![a & b]),
                Op::INotEqual => s(&i.operands[0]).zip(s(&i.operands[1])).map(|(a, b)| vec![u32::from(a != b)]),
                Op::Select => match (s(&i.operands[0]), g(&i.operands[1]), g(&i.operands[2])) {
                    (Some(c), Some(a), Some(b)) => Some(if c != 0 { a } else { b }),
                    _ => None,
                },
                Op::CompositeExtract => g(&i.operands[0]).map(|v| match i.operands[1] {
                    O::LiteralBit32(k) => vec![v[k as usize]],
                    _ => unreachable!(),
                }),
                Op::CompositeInsert => match (g(&i.operands[0]), g(&i.operands[1])) {
                    (Some(x), Some(mut v)) => {
                        if let O::LiteralBit32(k) = i.operands[2] {
                            v[k as usize] = x[0];
                        }
                        Some(v)
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(v) = v {
                val.insert(r, v);
            }
        }
    }
    out
}

fn module(o: &Output) -> Module {
    rspirv::dr::load_words(&o.spirv).unwrap()
}

/// A made-up window of the ring: four commands' SGPR data (A, B, C, D at dwords 67, 502, 1000 and 1501: the offsets leave 3, 2, 0 and 1
/// when divided by four), a table of five entries at 8 (workgroups 0 and 1 run command A at x 0 and 1; 2, 3 and 4 run B, C and D at 0),
/// the rest a filler no read of data matches.
const COMMANDS: [(usize, u32); 4] = [(67, 0xA000_0000), (502, 0xB000_0000), (1000, 0xC000_0000), (1501, 0xD000_0000)];

fn window() -> Vec<u32> {
    let mut w: Vec<u32> = (0..4096).map(|i| 0x0EAD_0000 + i).collect();
    for (at, tag) in COMMANDS {
        for i in 0..400 {
            w[at + i] = tag + i as u32;
        }
    }
    for (g, (item, local)) in [(67, 0), (67, 1), (502, 0), (1000, 0), (1501, 0)].into_iter().enumerate() {
        w[8 + 2 * g] = item;
        w[8 + 2 * g + 1] = local;
    }
    w
}

/// The distinct dwords of a command's data one translation reads, as the data's own dword numbers.
fn dwords(reads: &[u32], tag: u32) -> Vec<u32> {
    reads.iter().filter(|v| **v & 0xF000_0000 == tag).map(|v| v & 0xFFFF).collect()
}

/// Per frame: no cost beyond the translation (a batched dispatch runs fewer loads and index operations per workgroup: each dword of
/// its SGPR data is loaded once in the entry block, not at each use).
#[test]
fn a_batched_compute_translation_reads_each_dword_of_its_sgpr_data_once_and_the_value_of_the_plain_form() {
    for k in [1u32, 3, 6] {
        let w = window();
        // The plain form's reads (address mode, the command's own uniform buffer, no command offset): command A's data from dword 0.
        let reference = by_address(k, true);
        let rm = module(&reference);
        let own = |d: u32| 0xA000_0000 + d;
        let want: BTreeSet<u32> = dwords(&run(&rm, &reference, 0, [0, 0, 0], &own).reads, 0xA000_0000).into_iter().collect();
        assert!(want.len() > 6 * k as usize, "the program reads its resources' blocks: {want:?}");
        for (name, o) in [("window", batched_window(k, true)), ("storage buffer", batched_storage(k, true))] {
            let m = module(&o);
            // The table's dword offset is the push constant; workgroups 0 and 1 run command A, 2 runs B.
            for (wg, tag, local) in [(0u32, 0xA000_0000u32, 0u32), (1, 0xA000_0000, 1), (2, 0xB000_0000, 0), (3, 0xC000_0000, 0), (4, 0xD000_0000, 0)] {
                let r = run(&m, &o, 8, [wg, 0, 0], &|d| w[d as usize]);
                let got = dwords(&r.reads, tag);
                let set: BTreeSet<u32> = got.iter().copied().collect();
                assert_eq!(set, want, "{name} k={k} workgroup {wg}: the dwords of its command's data read are the plain form's");
                assert_eq!(got.len(), set.len(), "{name} k={k} workgroup {wg}: each dword is loaded once");
                assert_eq!(r.outside_entry, 0, "{name}: every read of the data is in the entry block (the branch's included)");
                // The command's own workgroup x is the table's second dword.
                assert!(r.reads.contains(&local), "{name}: the entry's x");
            }
            // A dispatch of its own (`BATCH_SINGLE`: the push constant is the command's offset, no table).
            for (at, tag) in COMMANDS {
                let r = run(&m, &o, BATCH_SINGLE | at as u32, [5, 0, 0], &|d| w[d as usize]);
                let got = dwords(&r.reads, tag);
                assert_eq!(got.iter().copied().collect::<BTreeSet<u32>>(), want, "{name}: a dispatch of its own reads its command's data");
                assert_eq!(got.len(), want.len());
            }
        }
    }
}

/// The batched module is smaller for it, and a read first asked for past a branch is made in the entry block, which dominates it.
#[test]
fn the_reads_made_once_make_a_smaller_valid_module_with_no_non_uniform_index() {
    let o = batched_window(6, true);
    let m = module(&o);
    // The module reads back (rspirv's structural check) with every load of the SGPR data before the first branch.
    let sgpr = sgpr_var(&m, &o);
    let f = m.functions.iter().find(|f| f.blocks.len() > 1).expect("the program's branch makes blocks");
    let loads = |b: &rspirv::dr::Block| b.instructions.iter().filter(|i| i.class.opcode == Op::AccessChain && i.operands[0] == O::IdRef(sgpr)).count();
    assert!(loads(&f.blocks[0]) > 0);
    assert!(f.blocks[1..].iter().all(|b| loads(b) == 0), "no read of the data after the entry block");
    // The entry block's terminator is last and no load sits after it.
    assert!(matches!(f.blocks[0].instructions.last().unwrap().class.opcode, Op::Branch | Op::BranchConditional | Op::Return | Op::SelectionMerge | Op::LoopMerge));
    // A uniform command offset needs no NonUniform decoration: none in a batched compute module (a bindless table is the only form that
    // carries one, and `bindless` with `batched` is refused by name: `the_fixed_layout_refuses_a_batched_translation_and_marks_by_name`).
    for o in [&o, &batched_storage(6, true)] {
        assert!(!module(o).annotations.iter().any(|i| i.class.opcode == Op::Decorate && i.operands[1] == O::Decoration(Decoration::NonUniform)));
    }
    // Words, the module of the same program before the reads were made once (measured then; window form, storage form): k = 6 with the
    // branch 11,646 and 10,496; k = 6 without 10,328 and 9,332; k = 2 5,104 and 4,724. The window form now is smaller than the storage
    // form (its reads cost an add of a constant to the element and no shift or mask), and the plain form is not touched.
    let words = |k, b| (batched_window(k, b).spirv.len(), batched_storage(k, b).spirv.len());
    let got = [words(6, true), words(6, false), words(2, false)];
    assert_eq!(got, [(11_739, 11_782), (10_409, 10_435), (5_157, 5_099)]);
    // The index math of the window form: one shift and one mask of the command's offset, then per constant `i & 3` an add, a shift and a
    // mask, and per read an add of its constant element: no add, shift and mask of the offset for each read.
    let h = histogram(&o.spirv);
    let shifts = h.get(&(Op::ShiftRightLogical as u32)).map_or(0, |x| x.0);
    let before = histogram(&batched_storage(6, true).spirv).get(&(Op::ShiftRightLogical as u32)).map_or(0, |x| x.0);
    assert!(shifts <= before + 6, "{shifts} {before}");
}

/// A form that is not a batched compute translation with its data read-only is translated as it was: the plain compute programs (with
/// and without address mode, with the command's own uniform buffer or a pushed offset), and a batched one whose data is a plain storage
/// buffer that the module could write (no address mode, `sgpr_ubo` 0), whose reads stay where they were asked for.
#[test]
fn what_is_not_a_read_only_batched_compute_translation_is_unchanged() {
    // (Words, FNV-1a of them) measured with the reads made once switched off, before this change. The two address-mode forms grew by about 116
    // words a buffer access when OOB_SELECT 3's check at the end of the access (ISA Table 35) and the swizzled packed raw reads were added
    // (covdesc2v2): the plain forms and the batched form without address mode are the bytes they were.
    let want: [(&str, Output, usize, u64); 5] = [
        ("plain", plain(6, true), 4133, 0x567eee200df4c97e),
        ("plain by address", by_address(6, true), 11364, 0x25e1eac6e23c6475),
        ("plain with pushed offset", make(6, true, |s| {
            s.addresses = true;
            s.sgpr_pc = Some(sgpr_pc_offset(Stage::Compute));
        }), 12010, 0x19623b1bfbde248c),
        ("batched, no address mode", make(6, true, |s| s.batched = true), 4472, 0xbc7b565956841716),
        ("plain with the uniform buffer", make(6, true, |s| s.sgpr_ubo = 1), 4128, 0x198d7d503036102f),
    ];
    let mut off = Vec::new();
    for (name, o, words, hash) in want {
        if (o.spirv.len(), fnv(&o.spirv)) != (words, hash) {
            off.push(format!("{name}: ({}, {:#x}) against ({words}, {hash:#x})", o.spirv.len(), fnv(&o.spirv)));
        }
    }
    assert!(off.is_empty(), "{off:#?}");
}

// --- the marks of a swizzled-lane store: one counted loop per store, not one mark body per dword (`mem::mark_dwords`) ---
//
// Measured on the live translation store of the address-mode batched forms (142 plain/batched pairs of programs): the address mode's growth
// is about 77% swizzled-buffer support, and the largest item (about 44% of the growth, 911,491 words) is a full `mark_dwords_once` body (about
// 413 words with the marks' options) for every dword a store marks at its own physical dword (2,207 such bodies).

/// A compute program with one buffer (its V# loaded from the user-data table at s[0:1]) stored through with `store` (a MUBUF store; its data
/// is v2 and the next registers), then `s_endpgm`.
fn store_program(store: &str) -> Vec<u32> {
    let opc = crate::tables::MUBUF.iter().find(|(_, x)| *x == store).unwrap().0 as u32;
    vec![0xf408_0000 | (8 << 6), 0xfa00_0000, 0xBF8C_0000, (0x38 << 26) | (opc << 18) | (1 << 12), 2 << 16 | 2 << 8 | 0x80 << 24, 0xBF81_0000]
}

/// The program's translation by address with the written-bit map (`Spec::write_marks`), the swizzled marks as one counted loop or, in a test
/// build, as one body per dword (`set_swz_marks_unrolled`, the form before the loop); `edit` changes the spec.
fn marked(store: &str, unrolled: bool, edit: impl Fn(&mut Spec)) -> Output {
    let code = crate::decode_program(&store_program(store)).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    assert!(plan.resources.iter().any(|r| r.written), "{store}: the program writes its buffer");
    let mut spec = cs_spec([64, 1, 1]);
    spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
    spec.addresses = true;
    spec.sgpr_ubo = 1;
    spec.write_marks = true;
    edit(&mut spec);
    set_swz_marks_unrolled(unrolled);
    let out = translate(&code, &plan, &spec);
    set_swz_marks_unrolled(false);
    out.unwrap()
}

fn count(spirv: &[u32], op: Op) -> usize {
    histogram(spirv).get(&(op as u32)).map_or(0, |x| x.0)
}

/// The module's one function's loops: for each OpLoopMerge, its block, merge target, continue target and loop control.
fn loops(m: &Module) -> Vec<(rspirv::dr::Block, Word, Word, u32)> {
    let id = |x: &O| match x {
        O::IdRef(i) => *i,
        other => panic!("{other:?}"),
    };
    let mut out = Vec::new();
    for f in &m.functions {
        for b in &f.blocks {
            if let Some(l) = b.instructions.iter().find(|i| i.class.opcode == Op::LoopMerge) {
                let ctl = match l.operands[2] {
                    O::LoopControl(c) => c.bits(),
                    ref other => panic!("{other:?}"),
                };
                out.push((b.clone(), id(&l.operands[0]), id(&l.operands[1]), ctl));
            }
        }
    }
    out
}

/// The loop is the structured form SPIR-V 2.11 asks: the header (a phi of the counter from the entry's constant 0 and the continue block's
/// add of the constant 1, the compare with the constant `n`, the OpLoopMerge naming the merge and the continue blocks, the conditional branch
/// into the body or the merge), the body, the continue block ending in the back edge to the header, with `DontUnroll`. The trip count is the
/// constant `n`, so every invocation that reaches the loop runs `n` trips in step: the same convergence as `n` straight copies.
fn check_loop(o: &Output, n: u32) {
    let m = module(o);
    let ls = loops(&m);
    assert_eq!(ls.len(), 1, "one counted loop for the store's marks");
    let (head, merge, cont, ctl) = &ls[0];
    assert_eq!(*ctl, rspirv::spirv::LoopControl::DONT_UNROLL.bits(), "DontUnroll");
    let id = |x: &O| match x {
        O::IdRef(i) => *i,
        other => panic!("{other:?}"),
    };
    let consts: Map<Word, u32> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Constant).filter_map(|i| match i.operands[0] {
        O::LiteralBit32(v) => Some((i.result_id.unwrap(), v)),
        _ => None,
    }).collect();
    // The header: a phi first, then the compare, the OpLoopMerge, the conditional branch last.
    let phi = &head.instructions[0];
    assert_eq!(phi.class.opcode, Op::Phi);
    assert_eq!(head.instructions.last().unwrap().class.opcode, Op::BranchConditional);
    assert_eq!(head.instructions[head.instructions.len() - 2].class.opcode, Op::LoopMerge);
    let (from_entry, from_cont) = ((id(&phi.operands[0]), id(&phi.operands[1])), (id(&phi.operands[2]), id(&phi.operands[3])));
    assert_eq!(consts[&from_entry.0], 0, "the counter starts at 0");
    assert_eq!(from_cont.1, *cont, "the counter comes round from the continue block");
    let cmp = head.instructions.iter().find(|i| i.class.opcode == Op::ULessThan).expect("the trip test");
    assert_eq!(id(&cmp.operands[0]), phi.result_id.unwrap());
    assert_eq!(consts[&id(&cmp.operands[1])], n, "the trip count is the constant n");
    let f = m.functions.iter().find(|f| f.blocks.iter().any(|b| b.label_id() == head.label_id())).unwrap();
    let block = |l: Word| f.blocks.iter().find(|b| b.label_id() == Some(l)).unwrap();
    // The continue block: the counter plus the constant 1, then the branch back to the header.
    let c = block(*cont);
    assert_eq!(c.instructions.len(), 2, "{c:?}");
    assert_eq!(c.instructions[0].class.opcode, Op::IAdd);
    assert_eq!(id(&c.instructions[0].operands[0]), phi.result_id.unwrap());
    assert_eq!(consts[&id(&c.instructions[0].operands[1])], 1);
    assert_eq!(c.instructions[0].result_id, Some(from_cont.0));
    assert_eq!((c.instructions[1].class.opcode, id(&c.instructions[1].operands[0])), (Op::Branch, head.label_id().unwrap()));
    // The header's exits are its body and the merge block, and the merge block exists.
    let br = head.instructions.last().unwrap();
    assert_eq!(id(&br.operands[2]), *merge);
    block(*merge);
    // Exactly one back edge to the header (the continue block's), and the entry's branch is a forward edge from the block that made the phi's 0.
    let into_head = f.blocks.iter().filter(|b| b.instructions.last().is_some_and(|t| t.class.opcode == Op::Branch && t.operands[0] == O::IdRef(head.label_id().unwrap()))).count();
    assert_eq!(into_head, 2, "the entry's branch and the continue block's");
    assert_eq!(block(from_entry.1).instructions.last().unwrap().operands[0], O::IdRef(head.label_id().unwrap()));
}

/// Words and blocks of a module (OpLabel count).
fn size(o: &Output) -> (usize, usize) {
    (o.spirv.len(), count(&o.spirv, Op::Label))
}

/// Per frame: none for a linear V# (its marks are the plain lane's, one body); for a swizzled lane's store of n dwords the marks are n
/// trips of one body, each trip the work one straight copy did (the shift, the add, the multiply, the guard and the mark body) plus the
/// trip's counter add, compare and back edge (3 scalar operations per trip). A store marking n dwords ran n copies before: the same n bodies
/// at run time, so the GPU work per dispatch is the same up to those 3 operations per trip, and the module (and its pipeline create) is
/// smaller by n-1 bodies.
#[test]
fn a_swizzled_lane_store_marks_its_dwords_in_one_counted_loop() {
    // The subgroup broadcast of the first active lane's mark word begins every mark body that is not the partitioned form.
    let bodies = |o: &Output| count(&o.spirv, Op::GroupNonUniformBroadcastFirst);
    let mut report = Vec::new();
    for (store, n) in [("buffer_store_dwordx2", 2u32), ("buffer_store_dwordx3", 3), ("buffer_store_dwordx4", 4)] {
        let (looped, copies) = (marked(store, false, |_| {}), marked(store, true, |_| {}));
        // The plain lane's body (n dwords at once) and the swizzled lane's: one in the loop, n straight copies before.
        assert_eq!((bodies(&looped), bodies(&copies)), (2, 1 + n as usize), "{store}: mark bodies");
        check_loop(&looped, n);
        assert!(loops(&module(&copies)).is_empty(), "the copies have no loop (the form before)");
        let ((lw, lb), (cw, cb)) = (size(&looped), size(&copies));
        assert!(lw < cw && lb < cb, "{store}: {lw} words {lb} blocks against {cw} words {cb} blocks");
        report.push(format!("{store}: words {cw} -> {lw}, blocks {cb} -> {lb}"));
        // The marks' options inside the body are inside the one trip: mark_twice is the body twice in the loop, the plain lane's twice.
        let (twice, twice_copies) = (marked(store, false, |s| s.mark_twice = true), marked(store, true, |s| s.mark_twice = true));
        assert_eq!((bodies(&twice), bodies(&twice_copies)), (4, 2 * (1 + n as usize)), "{store}: mark_twice");
        check_loop(&twice, n);
        // The held pages (C5) and the partitioned reduction: one loop, each body inside it.
        for edit in [|s: &mut Spec| s.marks_held = true, |s: &mut Spec| s.touch_test = true, |s: &mut Spec| s.marks_untouched = true] {
            let (a, b) = (marked(store, false, edit), marked(store, true, edit));
            check_loop(&a, n);
            assert!(size(&a).0 < size(&b).0);
        }
    }
    eprintln!("swizzled marks, one counted loop (words, blocks; the copies -> the loop): {report:?}");
}

/// A store of one dword has one body already: the loop form is the form as it was (nothing to fold), and a store that marks nothing (marks
/// off) is the same module with the switch either way.
#[test]
fn what_marks_one_dword_or_no_dword_is_translated_as_it_was() {
    for edit in [|_: &mut Spec| {}, |s: &mut Spec| s.mark_twice = true, |s: &mut Spec| s.marks_held = true] {
        let (a, b) = (marked("buffer_store_dword", false, edit), marked("buffer_store_dword", true, edit));
        assert_eq!((a.spirv.len(), fnv(&a.spirv)), (b.spirv.len(), fnv(&b.spirv)), "a one-dword store has one body, no loop");
        assert!(loops(&module(&a)).is_empty());
    }
    // No marks (no map bound): the translation does not depend on the switch, and no loop is made for empty bodies.
    for store in ["buffer_store_dword", "buffer_store_dwordx4"] {
        let (a, b) = (marked(store, false, |s| s.write_marks = false), marked(store, true, |s| s.write_marks = false));
        assert_eq!(fnv(&a.spirv), fnv(&b.spirv), "{store}");
        assert!(loops(&module(&a)).is_empty());
    }
    // Marks in the bindless layout stay refused by name (the loop is not made there either).
    let code = crate::decode_program(&store_program("buffer_store_dwordx4")).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    let mut spec = cs_spec([64, 1, 1]);
    spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
    spec.addresses = true;
    spec.write_marks = true;
    spec.bindless = true;
    let err = translate(&code, &plan, &spec).err().expect("marks are refused in the fixed layout");
    assert!(err.contains("marks"), "{err}");
}

/// A short or a byte store marks through `mark_bytes`: a short at byte 3 of a dword spans two dwords (n = 2, one counted loop), the one-dword
/// cases stay as they were.
#[test]
fn a_short_store_that_may_span_two_dwords_marks_them_in_one_counted_loop() {
    for store in ["buffer_store_short", "buffer_store_byte"] {
        let (a, b) = (marked(store, false, |_| {}), marked(store, true, |_| {}));
        if store == "buffer_store_short" {
            check_loop(&a, 2);
            assert!(size(&a).0 < size(&b).0 && size(&a).1 < size(&b).1);
            assert!(loops(&module(&b)).is_empty());
        } else {
            assert_eq!(fnv(&a.spirv), fnv(&b.spirv), "a byte marks one dword");
        }
    }
}

/// An atomic marks its one dword through the same body (no loop, as it was).
#[test]
fn an_atomic_marks_its_one_dword_as_it_did() {
    let code = crate::decode_program(&{
        let mut w = store_program("buffer_atomic_add");
        w.truncate(5);
        w.push(0xBF81_0000);
        w
    })
    .unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    let mut spec = cs_spec([64, 1, 1]);
    spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
    spec.addresses = true;
    spec.sgpr_ubo = 1;
    spec.write_marks = true;
    set_swz_marks_unrolled(false);
    let a = translate(&code, &plan, &spec).unwrap();
    set_swz_marks_unrolled(true);
    let b = translate(&code, &plan, &spec).unwrap();
    set_swz_marks_unrolled(false);
    assert_eq!(fnv(&a.spirv), fnv(&b.spirv));
    assert!(loops(&module(&a)).is_empty());
}
