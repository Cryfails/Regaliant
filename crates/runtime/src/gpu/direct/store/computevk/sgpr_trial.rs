//! Private paired timing of fixed-layout compute SPIR-V from a sealed store.

use super::{Aligned, ComputeProgram, binary_of, create, create_spirv, destroy, runtime_vk, vk};
use crate::gpu::spirv_code::{apply_module_nonce, fresh_module_nonce};
use rdna::translate::{Stage, push_sgpr_addr_offset};
use rspirv::binary::Assemble;
use rspirv::dr::{Instruction, Module, Operand};
use rspirv::spirv::{Decoration, ExecutionModel, MemoryAccess, Op, StorageClass, Word};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use Operand::{IdRef as R, LiteralBit32 as L32, LiteralBit64 as L64};

#[path = "ssa_trial.rs"]
mod ssa_trial;

#[path = "sgpr_offsets.rs"]
mod sgpr_offsets;

fn load_exact(words: &[Word]) -> Module {
    let module = rspirv::dr::load_words(words).expect("parse compute SPIR-V");
    assert!(module.assemble() == words, "inexact SPIR-V round trip");
    module
}

struct FixedLayout<'a> {
    globals: BTreeMap<Word, &'a Instruction>,
    entry: Word,
    base: Word,
    uint: Word,
    wide: Word,
}

impl<'a> FixedLayout<'a> {
    fn read(module: &'a Module) -> Self {
        let [entry] = module.entry_points.as_slice() else {
            panic!("expected one compute entry point");
        };
        let [
            Operand::ExecutionModel(ExecutionModel::GLCompute),
            R(entry),
            Operand::LiteralString(name),
            ..,
        ] = entry.operands.as_slice()
        else {
            panic!("expected a compute entry point");
        };
        assert_eq!(name, "main");
        let entry = *entry;
        let body = module
            .functions
            .last()
            .expect("compute module has no functions");
        assert_eq!(body.def_id(), Some(entry));

        let globals: BTreeMap<_, _> = module
            .types_global_values
            .iter()
            .filter_map(|inst| inst.result_id.map(|id| (id, inst)))
            .collect();
        let unsigned_type = |width| {
            let mut types = globals.iter().filter_map(|(&id, inst)| {
                (inst.class.opcode == Op::TypeInt && inst.operands == [L32(width), L32(0)])
                    .then_some(id)
            });
            let id = types.next().expect("missing unsigned integer type");
            assert!(types.next().is_none(), "ambiguous unsigned integer type");
            id
        };
        let (uint, wide) = (unsigned_type(32), unsigned_type(64));
        let mut layout = Self {
            globals,
            entry,
            base: 0,
            uint,
            wide,
        };
        let mut loads = body
            .blocks
            .iter()
            .flat_map(|block| block.instructions.windows(2));
        let base = loads
            .find_map(|pair| layout.push_member_load(module, &pair[0], &pair[1]))
            .expect("no fixed-layout compute push member 4 read");
        assert!(
            loads.all(|pair| layout
                .push_member_load(module, &pair[0], &pair[1])
                .is_none()),
            "ambiguous fixed-layout compute push member 4 read"
        );
        layout.base = base;
        layout
    }

    fn global(&self, id: Word, opcode: Op) -> Option<&'a Instruction> {
        self.globals
            .get(&id)
            .copied()
            .filter(|inst| inst.class.opcode == opcode)
    }

    fn pointer(&self, inst: &Instruction, storage: StorageClass) -> Option<Word> {
        let ty = self.global(inst.result_type?, Op::TypePointer)?;
        match ty.operands.as_slice() {
            [Operand::StorageClass(found), R(pointee)] if *found == storage => Some(*pointee),
            _ => None,
        }
    }

    fn push_member_load(
        &self,
        module: &Module,
        chain: &Instruction,
        load: &Instruction,
    ) -> Option<Word> {
        if chain.class.opcode != Op::AccessChain
            || self.pointer(chain, StorageClass::PushConstant) != Some(self.wide)
            || load.class.opcode != Op::Load
            || load.result_type != Some(self.wide)
            || load.operands != [R(chain.result_id?)]
        {
            return None;
        }
        let [R(var), R(index)] = chain.operands.as_slice() else {
            return None;
        };
        let index = self.global(*index, Op::Constant)?;
        let var = self.global(*var, Op::Variable)?;
        if index.result_type != Some(self.uint)
            || index.operands != [L32(4)]
            || var.operands != [Operand::StorageClass(StorageClass::PushConstant)]
        {
            return None;
        }
        let structure = self.pointer(var, StorageClass::PushConstant)?;
        let ty = self.global(structure, Op::TypeStruct)?;
        let offset = push_sgpr_addr_offset(Stage::Compute);
        let has_offset = module.annotations.iter().any(|inst| {
            inst.class.opcode == Op::MemberDecorate
                && inst.operands
                    == [
                        R(structure),
                        L32(4),
                        Operand::Decoration(Decoration::Offset),
                        L32(offset),
                    ]
        });
        (has_offset && ty.operands.get(4) == Some(&R(self.wide))).then_some(load.result_id?)
    }

    fn constant(&self, id: Word, ty: Word) -> &'a Instruction {
        let inst = self
            .global(id, Op::Constant)
            .expect("missing original constant");
        assert_eq!(inst.result_type, Some(ty), "original constant type");
        inst
    }
}

fn ids_used(inst: &Instruction) -> impl Iterator<Item = Word> + '_ {
    inst.result_type
        .into_iter()
        .chain(inst.operands.iter().filter_map(|operand| match *operand {
            R(id) | Operand::IdScope(id) | Operand::IdMemorySemantics(id) => Some(id),
            _ => None,
        }))
}

/// The original is sealed. Prove that assembling the rewrite only replaces
/// typed, single-use conversion and shift pairs with equivalent global constants.
/// The block walk compares every retained instruction, including each load in order.
fn check_delta(old: &Module, new: &Module, layout: &FixedLayout<'_>) -> (usize, usize) {
    assert_eq!(old.header, new.header, "module header changed");
    let old_globals = old.global_inst_iter().count();
    assert!(
        old.global_inst_iter()
            .eq(new.global_inst_iter().take(old_globals)),
        "original global instructions changed"
    );
    let constants: BTreeMap<_, _> = new
        .global_inst_iter()
        .skip(old_globals)
        .map(|inst| {
            assert_eq!(inst.class.opcode, Op::Constant);
            assert_eq!(inst.result_type, Some(layout.wide));
            let [L64(value)] = inst.operands.as_slice() else {
                panic!("added constant is not a 64-bit literal");
            };
            (*value, inst.result_id.unwrap())
        })
        .collect();
    assert_eq!(
        new.global_inst_iter().count() - old_globals,
        constants.len()
    );

    let bound = old.header.as_ref().unwrap().bound as usize;
    assert!(
        (1..=0x3f_ffff).contains(&bound),
        "unsupported SPIR-V id bound"
    );
    let mut uses = vec![0u8; bound];
    for id in old.all_inst_iter().flat_map(ids_used) {
        let count = &mut uses[id as usize];
        *count = count.saturating_add(1);
    }
    let annotated: BTreeSet<_> = old.annotations.iter().flat_map(ids_used).collect();
    assert_eq!(old.functions.len(), new.functions.len());
    let mut folded = 0;
    let mut expected_constants = BTreeMap::new();
    for (old, new) in old.functions.iter().zip(&new.functions) {
        if old.def_id() != Some(layout.entry) {
            assert!(
                old.all_inst_iter().eq(new.all_inst_iter()),
                "helper function changed"
            );
            continue;
        }
        assert!(old.def == new.def && old.end == new.end && old.parameters == new.parameters);
        assert_eq!(old.blocks.len(), new.blocks.len());
        for (old, new) in old.blocks.iter().zip(&new.blocks) {
            assert_eq!(old.label, new.label, "entry block label changed");
            let mut old = old.instructions.as_slice();
            for current in &new.instructions {
                if old.first() == Some(current) {
                    old = &old[1..];
                    continue;
                }
                let [convert, shift, add, pointer, load, ..] = old else {
                    panic!("unexpected instruction at the end of a block");
                };
                assert_eq!(convert.class.opcode, Op::UConvert);
                assert_eq!(shift.class.opcode, Op::ShiftLeftLogical);
                assert_eq!(add.class.opcode, Op::IAdd);
                assert_eq!(pointer.class.opcode, Op::ConvertUToPtr);
                assert_eq!(load.class.opcode, Op::Load);
                assert_eq!(convert.result_type, Some(layout.wide));
                assert_eq!(shift.result_type, Some(layout.wide));
                assert_eq!(add.result_type, Some(layout.wide));
                assert_eq!(
                    layout.pointer(pointer, StorageClass::PhysicalStorageBuffer),
                    Some(layout.uint)
                );
                assert_eq!(load.result_type, Some(layout.uint));

                let [R(index)] = convert.operands.as_slice() else {
                    panic!("unexpected conversion operand");
                };
                let [R(from), R(bits)] = shift.operands.as_slice() else {
                    panic!("unexpected shift operands");
                };
                assert!(!annotated.contains(index) && !annotated.contains(bits));
                let [L32(index)] = layout.constant(*index, layout.uint).operands.as_slice() else {
                    panic!("unexpected SGPR index constant");
                };
                assert_eq!(layout.constant(*bits, layout.wide).operands, [L64(2)]);

                let sh = shift.result_id.unwrap();
                assert_eq!(convert.result_id, Some(*from));
                assert_eq!(uses[*from as usize], 1, "conversion has other users");
                assert_eq!(uses[sh as usize], 1, "shift has other users");
                assert_eq!(add.operands, [R(layout.base), R(sh)]);
                assert_eq!(pointer.operands, [R(add.result_id.unwrap())]);
                assert_eq!(
                    load.operands,
                    [
                        R(pointer.result_id.unwrap()),
                        Operand::MemoryAccess(MemoryAccess::ALIGNED),
                        L32(4)
                    ]
                );

                let value = u64::from(*index) << 2;
                let id = *expected_constants.entry(value).or_insert(sh);
                assert_eq!(
                    constants.get(&value),
                    Some(&id),
                    "wrong folded offset or id"
                );
                assert_eq!(current.class.opcode, Op::IAdd);
                assert_eq!(current.result_type, add.result_type);
                assert_eq!(current.result_id, add.result_id);
                assert_eq!(current.operands, [R(layout.base), R(id)]);
                folded += 1;
                old = &old[3..];
            }
            assert!(old.is_empty(), "instructions disappeared from a block");
        }
    }
    assert_eq!(constants, expected_constants, "unused offset constants");
    (folded, constants.len())
}

#[test]
#[ignore = "requires a verified stored compute module and a shader object device"]
fn measure_sgpr_offsets_in_memory() {
    run_pair(offset_candidate);
}

#[path = "lod_trial.rs"]
mod lod_trial;

#[test]
#[ignore = "requires a verified stored compute module and a shader object device"]
fn measure_lod_tail_in_memory() {
    run_pair(lod_trial::candidate);
}

fn offset_candidate(old: &[Word], change: bool, key: u64) -> Vec<Word> {
    let evidence_start = Instant::now();
    let (new, folded, constants, fold_us) = {
        let baseline = load_exact(old);
        let layout = FixedLayout::read(&baseline);
        let mut candidate = baseline.clone();
        let start = Instant::now();
        sgpr_offsets::compute(
            &mut candidate,
            layout.entry,
            layout.base,
            layout.uint,
            layout.wide,
        );
        let fold_us = start.elapsed().as_micros();
        let new = candidate.assemble();
        drop(candidate);
        let candidate = load_exact(&new);
        let (folded, constants) = check_delta(&baseline, &candidate, &layout);
        (new, folded, constants, fold_us)
    };
    if change {
        assert!(
            new.len() < old.len() && folded >= 256,
            "expected the module to shrink"
        );
        assert_eq!(old.len() - new.len(), 9 * folded - 5 * constants);
    } else {
        assert!(
            new == old && folded == 0 && constants == 0,
            "control module changed"
        );
    }
    println!(
        "SGPR_DELTA {key:016x} folds={folded} constants={constants} fold_us={fold_us} proof_us={}",
        evidence_start.elapsed().as_micros() - fold_us
    );
    new
}

fn run_pair(rewrite: fn(&[Word], bool, u64) -> Vec<Word>) {
    use super::super as store;

    let _guard = crate::mem::test_state::DEVICE.lock();
    let path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let value = |key| std::env::var(key).unwrap();
    assert!(std::env::var_os("DS_SPIRV_NONCE").is_none());

    let key_text = value("DS_PAIR_KEY");
    assert_eq!(
        key_text.len(),
        16,
        "DS_PAIR_KEY must be 16 hexadecimal digits"
    );
    let key = u64::from_str_radix(&key_text, 16).unwrap();
    let change = match value("DS_PAIR_CHANGE").as_str() {
        "0" => false,
        "1" => true,
        _ => panic!("DS_PAIR_CHANGE must be 0 or 1"),
    };
    let old_first = match value("DS_PAIR_ORDER").as_str() {
        "old" => true,
        "new" => false,
        _ => panic!("DS_PAIR_ORDER must be old or new"),
    };
    let device = value("DS_PAIR_DEVICE");
    let program = ComputeProgram::read(&path("DS_PAIR_PROGRAM")).unwrap();
    assert_eq!(key, program.id());
    let spec = program.cs.key_spec().unwrap();
    assert!(
        spec.stage == Stage::Compute && spec.bindless && !spec.batched && spec.sgpr_pc.is_none()
    );
    assert!(!program.sgpr_pc && !spec.has_marks());
    assert!(spec.probe.is_none() && spec.dump.is_none() && spec.outlier.is_none());

    let bytes = store::read_limited(&path("DS_PAIR_ORIGINAL"), store::MAX_BINARY_BYTES).unwrap();
    assert!(
        bytes.len() >= 20
            && bytes.len() % 4 == 0
            && bytes.starts_with(&0x0723_0203u32.to_le_bytes())
    );
    assert_eq!(store::checksum(&bytes), program.cs.spirv_hash);
    let old: Vec<Word> = bytes
        .chunks_exact(4)
        .map(|w| Word::from_le_bytes(w.try_into().unwrap()))
        .collect();
    drop(bytes);

    let new = rewrite(&old, change, key);
    assert_eq!(change, old != new);

    crate::gpu::native_pass::direct::device::enable_tool();
    runtime_vk::init().unwrap();
    let c = runtime_vk::ctx();
    let d = c.direct.as_ref().unwrap();
    assert_eq!(
        store::vulkan::Identity::query(c).unwrap().folder_name(),
        device
    );
    store::tool::set_bindless_records(true);
    let offer = crate::gpu::offer::shader_current().expect("shader device offer unavailable");
    let mut arms = [("old", &old), ("new", &new)];
    if !old_first {
        arms.swap(0, 1);
    }
    for (arm, words) in arms {
        if let Some(missing) = offer.module_missing(words) {
            panic!("{arm}: {}", missing.detail());
        }
    }

    let mut previous = None;
    for (arm, words) in arms {
        let nonce = (0..64)
            .map(|_| fresh_module_nonce())
            .find(|&nonce| Some(nonce) != previous && nonce != words[2])
            .expect("could not get a fresh generator word");
        previous = Some(nonce);
        let module = apply_module_nonce(Cow::Borrowed(words.as_slice()), Some(nonce));
        assert_eq!(module[2], nonce);
        assert_eq!(&module[..2], &words[..2]);
        assert_eq!(&module[3..], &words[3..]);

        let start = Instant::now();
        let shader = create_spirv(c, d, &program, &module).unwrap();
        let driver_us = start.elapsed().as_micros();
        let bytes = binary_of(c, d, shader.shader);
        destroy(c, d, shader);
        let bytes = bytes.unwrap();
        let aligned = Aligned::from_bytes(&bytes);
        let start = Instant::now();
        let checked = create(
            c,
            d,
            &program,
            vk::ShaderCodeTypeEXT::BINARY,
            aligned.bytes(),
            None,
        )
        .unwrap();
        let reload_us = start.elapsed().as_micros();
        destroy(c, d, checked);
        println!(
            "SGPR_PAIR {key:016x} arm={arm} words={} generator={nonce:08x} driver_us={driver_us} bytes={} reload_us={reload_us}",
            module.len(),
            bytes.len()
        );
    }
}
