//! Execute the selector's emitted SPIR-V data flow with a private table block.
//! The fixture injects the byte offset where the translated scalar T# load
//! writes it. It stops at the image array index, before descriptor access.

use super::{DWORD_MAX, Decision, DecisionWatch, Partitions, TABLE_ROW_BYTES, Watch, window_endpoints, windows};
use crate::gpu::native_frame::bindless::TableLayout;
use crate::gpu::native_frame::compute::decisive_table_visit;
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::RangeRule as R;
use rdna::{
    analysis::{self, Plan, ResKind},
    translate::{self as tr, ImageDim, NumClass, ResSpec},
};
use rspirv::{
    dr::{Instruction, Module, Operand},
    spirv::{Op, StorageClass, Word},
};
use std::collections::{BTreeMap, BTreeSet};

const INDEX: &str = "translated_table_index_inside_bound_count";
const SLOT: &str = "translated_table_selected_slot_nonzero";
const OWNER: &str = "compute.rs::read_table";
pub(super) const INDEX_DECISION: Decision = Decision::new(OWNER, R::TableRowIndex, INDEX);
pub(super) const SLOT_DECISION: Decision = Decision::new(OWNER, R::TableSelection, SLOT);
const BLOCK_ADDRESS: u64 = 1 << 32;

fn translate_selector() -> (Plan, usize, Module) {
    let op = |table: &[(u16, &str)], name| {
        u32::from(
            table
                .iter()
                .find(|(_, names)| names.split('/').next() == Some(name))
                .unwrap()
                .0,
        )
    };
    use rdna::tables::{MIMG, SOP2};
    let scalar = |name, inline: u32| {
        (0b10 << 30) | (op(SOP2, name) << 23) | (2 << 16) | ((128 + inline) << 8) | 2
    };
    // s_and_b32; s_lshl_b32; s_load_dwordx8 from the pointer plus
    // scalar offset; s_waitcnt; image_load; s_endpgm.
    let words = [
        scalar("s_and_b32", 3),
        scalar("s_lshl_b32", 5),
        0xf40c_0200,
        0x0400_0000,
        0xbf8c_c07f,
        (0x3C << 26) | (op(MIMG, "image_load") << 18) | (0xF << 8) | (1 << 3),
        4 << 8 | 2 << 16,
        0xBF81_0000,
    ];
    let code = rdna::decode_native_program(&words).unwrap();
    let plan = analysis::analyze_native(&code, 4, 0, &analysis::Seeds::default());
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    let table = plan
        .resources
        .iter()
        .position(|r| r.kind == ResKind::ImageTable)
        .unwrap();
    let mut spec = tr::Spec::from_words(concat!(
        "s2 c 4 0 0 0 0 32,1,1 0 0 - - - - 0 0 0 - ",
        "0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - -",
    ))
    .unwrap();
    spec.bindless = true;
    // The native fixed layout places the analysed global source and the
    // SGPR block behind device addresses. No per-program buffer set exists.
    spec.addresses = true;
    spec.resources = plan
        .resources
        .iter()
        .map(|r| match r.kind {
            ResKind::ImageTable => ResSpec::Image {
                dim: ImageDim::D2,
                class: NumClass::Float,
                depth: false,
            },
            _ => ResSpec::Global,
        })
        .collect();
    let output = tr::translate(&code, &plan, &spec).unwrap();
    (plan, table, rspirv::dr::load_words(&output.spirv).unwrap())
}

fn id(ins: &Instruction, n: usize) -> Word {
    let Operand::IdRef(id) = ins.operands[n] else {
        panic!("expected SSA operand: {ins:?}")
    };
    id
}

struct Selector<'a> {
    code: BTreeMap<Word, &'a Instruction>,
    offset: Word,
    block: Word,
    in_range: Word,
    selected: Word,
    slot: Word,
}

impl<'a> Selector<'a> {
    fn of(module: &'a Module) -> Self {
        let code: BTreeMap<_, _> = module
            .all_inst_iter()
            .filter_map(|ins| ins.result_id.map(|result| (result, ins)))
            .collect();
        let image_load = code
            .values()
            .find(|ins| {
                ins.class.opcode == Op::Load
                    && ins
                        .result_type
                        .is_some_and(|ty| code[&ty].class.opcode == Op::TypeImage)
            })
            .expect("translated image load");
        let array_ptr = code[&id(image_load, 0)];
        assert_eq!(array_ptr.class.opcode, Op::AccessChain);
        let slot = id(array_ptr, 1);
        let slot_select = code[&slot];
        assert_eq!(slot_select.class.opcode, Op::Select);
        let selected = id(slot_select, 0);
        let guarded = code[&selected];
        assert_eq!(guarded.class.opcode, Op::LogicalAnd);
        let in_range = id(guarded, 0);
        let index_compare = code[&in_range];
        assert_eq!(index_compare.class.opcode, Op::ULessThan);
        let shift = code[&id(index_compare, 0)];
        assert_eq!(shift.class.opcode, Op::ShiftRightLogical);
        let offset = id(shift, 0);
        assert_eq!(code[&offset].class.opcode, Op::Load);
        let len = code[&id(index_compare, 1)];
        assert_eq!(len.class.opcode, Op::Load);
        let len_ptr = code[&id(len, 0)];
        assert_eq!(len_ptr.class.opcode, Op::ConvertUToPtr);
        let len_addr = code[&id(len_ptr, 0)];
        assert_eq!(len_addr.class.opcode, Op::IAdd);
        let block = id(len_addr, 0);
        let block_load = code[&block];
        assert_eq!(block_load.class.opcode, Op::Load);
        let push_member = code[&id(block_load, 0)];
        assert_eq!(push_member.class.opcode, Op::AccessChain);
        let pointer_type = code[&push_member.result_type.unwrap()];
        assert_eq!(
            pointer_type.operands[0],
            Operand::StorageClass(StorageClass::PushConstant)
        );
        Self {
            code,
            offset,
            block,
            in_range,
            selected,
            slot,
        }
    }

    // Small evaluator for just the selector's integer SSA graph. Every
    // operation and memory index comes from the module. Any unexpected
    // producer aborts the test instead of silently supplying a value.
    fn value(&self, value: Word, offset: u32, data: &[u32], watch: impl Watch) -> u64 {
        if value == self.offset {
            return u64::from(offset);
        }
        if value == self.block {
            return BLOCK_ADDRESS;
        }
        let ins = self.code[&value];
        let arg = |n| self.value(id(ins, n), offset, data, watch);
        let int = |value| {
            let ty = self.code[&ins.result_type.unwrap()];
            assert_eq!(ty.class.opcode, Op::TypeInt);
            match ty.operands[0] {
                Operand::LiteralBit32(32) => value & u64::from(u32::MAX),
                Operand::LiteralBit32(64) => value,
                _ => panic!("unexpected selector integer width: {ty:?}"),
            }
        };
        let result = match ins.class.opcode {
            Op::Constant => match ins.operands[0] {
                Operand::LiteralBit32(value) => u64::from(value),
                Operand::LiteralBit64(value) => value,
                _ => panic!("{ins:?}"),
            },
            Op::ShiftRightLogical => arg(0) >> arg(1),
            Op::ShiftLeftLogical => int(arg(0) << arg(1)),
            Op::ULessThan => u64::from(arg(0) < arg(1)),
            Op::INotEqual => u64::from(arg(0) != arg(1)),
            Op::LogicalAnd => arg(0) & arg(1),
            Op::Select => arg(if arg(0) != 0 { 1 } else { 2 }),
            Op::IAdd => int(arg(0).wrapping_add(arg(1))),
            Op::ISub => int(arg(0).wrapping_sub(arg(1))),
            Op::UConvert => int(arg(0)),
            Op::ConvertUToPtr => arg(0),
            Op::Load => {
                let pointer = self.code[&id(ins, 0)];
                let pointer_type = self.code[&pointer.result_type.unwrap()];
                assert_eq!(pointer.class.opcode, Op::ConvertUToPtr);
                assert_eq!(
                    pointer_type.operands[0],
                    Operand::StorageClass(StorageClass::PhysicalStorageBuffer)
                );
                let byte = arg(0)
                    .checked_sub(BLOCK_ADDRESS)
                    .expect("physical load from fixture's SGPR block");
                assert_eq!(byte % 4, 0);
                u64::from(data[usize::try_from(byte / 4).unwrap()])
            }
            _ => panic!("unexpected selector producer: {ins:?}"),
        };
        let branch = if value == self.in_range {
            Some((R::TableRowIndex, INDEX))
        } else if value == self.selected {
            Some((R::TableSelection, SLOT))
        } else {
            None
        };
        if let Some((rule, branch)) = branch {
            decisive_table_visit(watch, rule, 0, branch, result != 0, Some(u64::from(offset)));
        }
        result
    }
}

pub(super) fn exercise(watch: &DecisionWatch<'_, '_>, partitions: &mut Partitions) {
    let (plan, table, code) = translate_selector();
    let program = Selector::of(&code);
    let layout = TableLayout::of(&plan, &[], table);
    let fixed = u64::from(tr::IMAGE_TABLE_LEN);
    let max = u64::from(tr::IMAGE_TABLE_MAX);
    let max_index = DWORD_MAX / TABLE_ROW_BYTES;
    let mut required = BTreeSet::new();
    for count in window_endpoints(max, [1, fixed, fixed + 1]) {
        for index in window_endpoints(max_index, [1, fixed, count, count + 1]) {
            for residue in 0..TABLE_ROW_BYTES {
                for slot in [0, 1 + index, DWORD_MAX] {
                    required.insert((count, index, residue, slot));
                }
            }
        }
    }

    // Quotient classes have cuts at the fixed prefix and the dynamic
    // count. The order of those cuts is constant for count < fixed,
    // count == fixed, and count > fixed. Count zero is distinct. Every
    // offset decomposes into this quotient and one of 32 residues. The
    // slot guard compares the full loaded u32 only with zero.
    let cases = || {
        windows(max, &[1, fixed, fixed + 1])
            .into_iter()
            .flat_map(|count| {
                windows(max_index, &[1, fixed, count, count + 1])
                    .into_iter()
                    .flat_map(move |index| {
                        (0..TABLE_ROW_BYTES).flat_map(move |residue| {
                            // Distinct nonzero words also prove that the
                            // selected row supplies the actual slot.
                            [0, 1 + index, DWORD_MAX].map(|bound| (count, index, residue, bound))
                        })
                    })
            })
    };
    for decision in [INDEX_DECISION, SLOT_DECISION] {
        let mut remaining = required.clone();
        let mut data = Vec::new();
        let mut table_data = None;
        partitions.prove(
            watch,
            decision,
            "Every byte-offset residue; quotient intervals cut at the physical prefix and loaded count, including both orders and equality of the cuts; zero and nonzero loaded slot.",
            required.len(),
            cases(),
            |(count, index, residue, bound)| {
                assert!(remaining.remove(&(count, index, residue, bound)), "unexpected or duplicate selector class");
                if !table_data.is_some_and(|(previous, _)| previous == count) {
                    data.resize(
                        (tr::sgpr_data_dwords_bindless(&plan) as usize).next_multiple_of(4),
                        0,
                    );
                    let extent = layout.reserve(&mut data, count as usize);
                    table_data = Some((count, layout.entries(extent)));
                }
                let (_, rows) = table_data.unwrap();
                let byte = (index * TABLE_ROW_BYTES + residue) as u32;
                data[rows.at(0)] = 37;
                if index < count {
                    data[rows.at(index as usize)] = bound as u32;
                }
                let slot =
                    watch.under_predicate(OWNER, || program.value(program.slot, byte, &data, watch));
                let in_range = index < count;
                let taken = in_range && bound != 0;
                assert_eq!(
                    slot,
                    if taken { bound } else { 0 },
                    "{count} {byte} {bound}"
                );
                Some(if decision == INDEX_DECISION {
                    in_range
                } else {
                    taken
                })
            },
        );
        assert!(remaining.is_empty(), "selector fixture omitted required classes");
    }
}
