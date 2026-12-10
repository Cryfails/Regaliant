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
    assert_eq!(words(6, true), (10_134, 10_181));
    assert_eq!(words(6, false), (9_032, 9_062));
    assert_eq!(words(2, false), (4_692, 4_634));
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
    // (Words, FNV-1a of them) measured with the reads made once switched off, before this change.
    let want: [(&str, Output, usize, u64); 5] = [
        ("plain", plain(6, true), 4133, 0x567eee200df4c97e),
        ("plain by address", by_address(6, true), 9759, 0xfd8c3f1198827cb9),
        ("plain with pushed offset", make(6, true, |s| {
            s.addresses = true;
            s.sgpr_pc = Some(sgpr_pc_offset(Stage::Compute));
        }), 10409, 0x1082814e53f7125),
        ("batched, no address mode", make(6, true, |s| s.batched = true), 4472, 0xbc7b565956841716),
        ("plain with the uniform buffer", make(6, true, |s| s.sgpr_ubo = 1), 4128, 0x198d7d503036102f),
    ];
    for (name, o, words, hash) in want {
        assert_eq!((o.spirv.len(), fnv(&o.spirv)), (words, hash), "{name}");
    }
}
