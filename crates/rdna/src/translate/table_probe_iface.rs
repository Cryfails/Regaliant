//! Validate the extra DrawIndex varying against the interface that the
//! native translator emitted, including semantic remapping and zero exports.

use super::{R, TABLE_PROBE_VARYING_CONFLICT, TABLE_PROBE_VARYING_LIMIT};
use rspirv::{dr::{Instruction, Module, Operand}, spirv::{Decoration, Op, StorageClass, Word}};
use std::collections::{HashMap, HashSet};

pub(super) fn check(
    module: &Module, interface: &[Word], added: Word, storage: StorageClass, location: u32, limit: u32,
) -> R<()> {
    // Vulkan Shader Interfaces: "All variables in both the built-in interface
    // block and the user-defined variable interface count against these limits."
    if location >= limit / 4 {
        return Err(TABLE_PROBE_VARYING_LIMIT.into());
    }
    let declarations: HashMap<_, _> = module.types_global_values.iter()
        .filter_map(|decl| Some((decl.result_id?, decl))).collect();
    let mut locations = HashMap::new();
    let mut per_vertex = HashSet::new();
    for decoration in &module.annotations {
        if decoration.class.opcode != Op::Decorate { continue; }
        match decoration.operands.as_slice() {
            [Operand::IdRef(target), Operand::Decoration(Decoration::Location), Operand::LiteralBit32(value)] => {
                locations.insert(*target, *value);
            }
            [Operand::IdRef(target), Operand::Decoration(Decoration::PerVertexKHR)] => {
                per_vertex.insert(*target);
            }
            _ => {}
        }
    }
    let mut components = 0u32;
    for &id in interface {
        let var = declarations.get(&id).ok_or(TABLE_PROBE_VARYING_LIMIT)?;
        if var.class.opcode != Op::Variable || var.operands.first() != Some(&Operand::StorageClass(storage)) {
            continue;
        }
        let amount = var.result_type.and_then(|ptr| {
            let ptr = declarations.get(&ptr)?;
            let ty = id_ref(ptr.operands.get(1)?)?;
            let ty = if per_vertex.contains(&id) {
                // Vulkan: the per-vertex fragment input's outer array is
                // disregarded for interface matching and Location assignment.
                let array = declarations.get(&ty)?;
                if array.class.opcode != Op::TypeArray { return None; }
                id_ref(array.operands.first()?)?
            } else {
                ty
            };
            count(&declarations, ty)
        }).ok_or(TABLE_PROBE_VARYING_LIMIT)?;
        if id != added && locations.get(&id).is_some_and(|&start| {
            (start..start.saturating_add(amount.div_ceil(4))).contains(&location)
        }) {
            return Err(TABLE_PROBE_VARYING_CONFLICT.into());
        }
        components = components.checked_add(amount).ok_or(TABLE_PROBE_VARYING_LIMIT)?;
    }
    if components > limit {
        return Err(TABLE_PROBE_VARYING_LIMIT.into());
    }
    Ok(())
}

fn id_ref(operand: &Operand) -> Option<Word> {
    match *operand {
        Operand::IdRef(id) => Some(id),
        _ => None,
    }
}

fn literal(operand: &Operand) -> Option<u32> {
    match *operand {
        Operand::LiteralBit32(word) => Some(word),
        _ => None,
    }
}

fn count(declarations: &HashMap<Word, &Instruction>, id: Word) -> Option<u32> {
    let ty = declarations.get(&id)?;
    match ty.class.opcode {
        Op::TypeBool => Some(1),
        Op::TypeInt | Op::TypeFloat => Some(literal(ty.operands.first()?)?.div_ceil(32)),
        Op::TypeVector | Op::TypeMatrix => {
            let element = count(declarations, id_ref(ty.operands.first()?)?)?;
            element.checked_mul(literal(ty.operands.get(1)?)?)
        }
        Op::TypeArray => {
            let element = count(declarations, id_ref(ty.operands.first()?)?)?;
            let length = declarations.get(&id_ref(ty.operands.get(1)?)?)?;
            if length.class.opcode != Op::Constant { return None; }
            element.checked_mul(literal(length.operands.first()?)?)
        }
        Op::TypeStruct => ty.operands.iter().try_fold(0u32, |sum, ty| {
            sum.checked_add(count(declarations, id_ref(ty)?)?)
        }),
        _ => None,
    }
}
