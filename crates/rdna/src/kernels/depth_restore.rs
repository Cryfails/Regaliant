//! Utility graphics shaders that restore logical multisampled attachment values.

use super::{global, Assemble, Builder, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, Operand, SelectionControl, StorageClass, Word, spirv};

pub const PUSH_WORDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    Depth16,
    Uint16,
    Depth32,
    StencilReference,
    StencilBit,
}

fn builtin(b: &mut Builder, ty: Word, storage: StorageClass, kind: BuiltIn) -> Word {
    let ptr = b.type_pointer(None, storage, ty);
    let var = global(b, ptr, storage);
    b.decorate(var, Decoration::BuiltIn, [Operand::BuiltIn(kind)]);
    var
}

pub fn vertex() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let f32t = b.type_float(32, None);
    let v4f = b.type_vector(f32t, 4);
    let i32t = b.type_int(32, 1);
    let boolt = b.type_bool();
    let index = builtin(&mut b, i32t, StorageClass::Input, BuiltIn::VertexIndex);
    let pos = builtin(&mut b, v4f, StorageClass::Output, BuiltIn::Position);
    let i1 = b.constant_bit32(i32t, 1);
    let i2 = b.constant_bit32(i32t, 2);
    let neg = b.constant_bit32(f32t, (-1.0f32).to_bits());
    let far = b.constant_bit32(f32t, 3.0f32.to_bits());
    let z = b.constant_bit32(f32t, 0.0f32.to_bits());
    let w = b.constant_bit32(f32t, 1.0f32.to_bits());
    let ty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ty).unwrap();
    b.begin_block(None).unwrap();
    let i = b.load(i32t, None, index, None, []).unwrap();
    let right = b.i_equal(boolt, None, i, i1).unwrap();
    let bottom = b.i_equal(boolt, None, i, i2).unwrap();
    let x = b.select(f32t, None, right, far, neg).unwrap();
    let y = b.select(f32t, None, bottom, far, neg).unwrap();
    let p = b.composite_construct(v4f, None, [x, y, z, w]).unwrap();
    b.store(pos, p, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, f, "main", [index, pos]);
    b.module().assemble()
}

/// Push words: plane address low/high, byte stride, row width, height, origin x/y, sample or stencil bit.
/// The sample and bit share a word: sample in the low bits and stencil bit mask at bit 8.
pub fn fragment(output: Output, sample_rate: bool, signed_zero: bool, denorm: bool) -> Vec<u32> {
    fragment_module(output, sample_rate, signed_zero, denorm).expect("depth restore fragment SPIR-V")
}

fn fragment_module(output: Output, sample_rate: bool, signed_zero: bool, denorm: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    if sample_rate {
        b.capability(Capability::SampleRateShading);
    }
    if output == Output::StencilReference {
        b.capability(Capability::StencilExportEXT);
    }
    if signed_zero {
        b.capability(Capability::SignedZeroInfNanPreserve);
    }
    if denorm {
        b.capability(Capability::DenormPreserve);
    }
    b.extension("SPV_KHR_physical_storage_buffer");
    if output == Output::StencilReference {
        b.extension("SPV_EXT_shader_stencil_export");
    }
    if signed_zero || denorm {
        b.extension("SPV_KHR_float_controls");
    }
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let u64t = b.type_int(64, 0);
    let f32t = b.type_float(32, None);
    let v4f = b.type_vector(f32t, 4);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let pc = b.type_struct(vec![u32t; PUSH_WORDS]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..PUSH_WORDS as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_word = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pc, StorageClass::PushConstant);
    let coord = builtin(&mut b, v4f, StorageClass::Input, BuiltIn::FragCoord);
    let sample = sample_rate.then(|| builtin(&mut b, i32t, StorageClass::Input, BuiltIn::SampleId));
    // Vulkan VUID-StandaloneSpirv-Flat-04744 applies to signed integer
    // fragment inputs, including the SampleId builtin.
    if let Some(sample) = sample {
        b.decorate(sample, Decoration::Flat, []);
    }
    let value = match output {
        Output::Depth16 | Output::Depth32 => Some(builtin(&mut b, f32t, StorageClass::Output, BuiltIn::FragDepth)),
        Output::Uint16 => {
            let ptr = b.type_pointer(None, StorageClass::Output, u32t);
            let var = global(&mut b, ptr, StorageClass::Output);
            b.decorate(var, Decoration::Location, [lit(0)]);
            Some(var)
        }
        Output::StencilReference => Some(builtin(&mut b, i32t, StorageClass::Output, BuiltIn::FragStencilRefEXT)),
        Output::StencilBit => None,
    };
    let mut interface = vec![coord];
    interface.extend(sample);
    interface.extend(value);
    let zero = b.constant_bit32(u32t, 0);
    let k3 = b.constant_bit32(u32t, 3);
    let k8 = b.constant_bit32(u32t, 8);
    let kff = b.constant_bit32(u32t, 0xff);
    let aligned = b.constant_bit32(u32t, !3);
    let word_shift = b.constant_bit64(u64t, 32);
    let ty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ty)?;
    b.begin_block(None)?;
    let mut words = Vec::with_capacity(PUSH_WORDS);
    for i in 0..PUSH_WORDS as u32 {
        let k = b.constant_bit32(u32t, i);
        let p = b.access_chain(p_word, None, pc, [k])?;
        words.push(b.load(u32t, None, p, None, [])?);
    }
    let [alo, ahi, stride, width, height, origin_x, origin_y, sample_and_bit]: [Word; PUSH_WORDS] = words.try_into().unwrap();
    let coord = b.load(v4f, None, coord, None, [])?;
    let x = b.composite_extract(f32t, None, coord, [0])?;
    let y = b.composite_extract(f32t, None, coord, [1])?;
    let x = b.convert_f_to_s(i32t, None, x)?;
    let y = b.convert_f_to_s(i32t, None, y)?;
    let x = b.bitcast(u32t, None, x)?;
    let y = b.bitcast(u32t, None, y)?;
    let x = b.i_sub(u32t, None, x, origin_x)?;
    let y = b.i_sub(u32t, None, y, origin_y)?;
    let x_ok = b.u_less_than(boolt, None, x, width)?;
    let y_ok = b.u_less_than(boolt, None, y, height)?;
    let in_rect = b.logical_and(boolt, None, x_ok, y_ok)?;
    let (load, kill, end) = (b.id(), b.id(), b.id());
    // Helper invocations can extend beyond the scissor. Keep every load inside the staged rectangle.
    b.selection_merge(end, SelectionControl::NONE)?;
    b.branch_conditional(in_rect, load, kill, [])?;
    b.begin_block(Some(kill))?;
    b.kill()?;
    b.begin_block(Some(load))?;
    let s = match sample {
        Some(sample) => {
            let s = b.load(i32t, None, sample, None, [])?;
            b.bitcast(u32t, None, s)?
        }
        None => b.bitwise_and(u32t, None, sample_and_bit, kff)?,
    };
    let row = b.i_mul(u32t, None, y, width)?;
    let pixel = b.i_add(u32t, None, row, x)?;
    let half = matches!(output, Output::Depth16 | Output::Uint16);
    let bytes = b.constant_bit32(u32t, if half { 2 } else if output == Output::Depth32 { 4 } else { 1 });
    let pixel = b.i_mul(u32t, None, pixel, bytes)?;
    let plane = b.i_mul(u32t, None, s, stride)?;
    let offset = b.i_add(u32t, None, plane, pixel)?;
    let word = b.bitwise_and(u32t, None, offset, aligned)?;
    let word = b.u_convert(u64t, None, word)?;
    let lo = b.u_convert(u64t, None, alo)?;
    let hi = b.u_convert(u64t, None, ahi)?;
    let hi = b.shift_left_logical(u64t, None, hi, word_shift)?;
    let addr = b.bitwise_or(u64t, None, hi, lo)?;
    let addr = b.i_add(u64t, None, addr, word)?;
    let ptr = b.convert_u_to_ptr(p_dev, None, addr)?;
    let word = b.load(u32t, None, ptr, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])?;
    let word = if output == Output::Depth32 {
        word
    } else {
        let byte = b.bitwise_and(u32t, None, offset, k3)?;
        let shift = b.i_mul(u32t, None, byte, k8)?;
        let count = b.constant_bit32(u32t, if half { 16 } else { 8 });
        b.bit_field_u_extract(u32t, None, word, shift, count)?
    };
    match output {
        Output::Uint16 => b.store(value.unwrap(), word, None, [])?,
        Output::Depth16 => {
            // The runtime admits only the UNORM values Vulkan guarantees
            // exact in both directions for this route.
            let lo = b.constant_bit32(f32t, 0.0f32.to_bits());
            let hi = b.constant_bit32(f32t, 1.0f32.to_bits());
            let is_zero = b.i_equal(boolt, None, word, zero)?;
            let f = b.select(f32t, None, is_zero, lo, hi)?;
            b.store(value.unwrap(), f, None, [])?;
        }
        Output::Depth32 => {
            let f = b.bitcast(f32t, None, word)?;
            b.store(value.unwrap(), f, None, [])?;
        }
        Output::StencilReference => {
            let r = b.bitcast(i32t, None, word)?;
            b.store(value.unwrap(), r, None, [])?;
        }
        Output::StencilBit => {
            let bit = b.shift_right_logical(u32t, None, sample_and_bit, k8)?;
            let reset = b.i_equal(boolt, None, bit, zero)?;
            let masked = b.bitwise_and(u32t, None, word, bit)?;
            let set = b.i_not_equal(boolt, None, masked, zero)?;
            let set = b.logical_or(boolt, None, set, reset)?;
            let (discard, keep) = (b.id(), b.id());
            b.selection_merge(keep, SelectionControl::NONE)?;
            b.branch_conditional(set, keep, discard, [])?;
            b.begin_block(Some(discard))?;
            b.kill()?;
            b.begin_block(Some(keep))?;
        }
    }
    b.branch(end)?;
    b.begin_block(Some(end))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::Fragment, f, "main", interface);
    b.execution_mode(f, ExecutionMode::OriginUpperLeft, []);
    // Vulkan Fragment Operations: writing FragDepth replaces the depth used
    // by late depth testing. FragStencilRefEXT replaces the stencil reference.
    match output {
        Output::Depth16 | Output::Depth32 => b.execution_mode(f, ExecutionMode::DepthReplacing, []),
        Output::StencilReference => b.execution_mode(f, ExecutionMode::StencilRefReplacingEXT, []),
        Output::StencilBit | Output::Uint16 => {}
    }
    if signed_zero {
        b.execution_mode(f, ExecutionMode::SignedZeroInfNanPreserve, [32]);
    }
    if denorm {
        b.execution_mode(f, ExecutionMode::DenormPreserve, [32]);
    }
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depthslice8_stencil_masked_reset_draw_reads_the_pushed_sample() {
        use spirv::Op;
        let module = rspirv::dr::load_words(fragment(Output::StencilBit, false, false, false)).unwrap();
        assert!(!module.capabilities.iter().any(|i| i.operands == [Operand::Capability(Capability::SampleRateShading)]));
        assert!(module.all_inst_iter().any(|i| i.class.opcode == Op::BitwiseAnd));
        assert!(module.all_inst_iter().any(|i| i.class.opcode == Op::LogicalOr));
    }

    #[test]
    fn depthslice7_shader_routes() {
        for output in [Output::Depth16, Output::Uint16, Output::Depth32, Output::StencilReference, Output::StencilBit] {
            for sample in [false, true] {
                let words = fragment(output, sample, output == Output::Depth32, output == Output::Depth32);
                let m = rspirv::dr::load_words(words).unwrap();
                let has_cap = |cap| m.capabilities.iter().any(|i| i.operands == [Operand::Capability(cap)]);
                assert_eq!(has_cap(Capability::SampleRateShading), sample);
                assert_eq!(has_cap(Capability::StencilExportEXT), output == Output::StencilReference);
                let has_mode = |mode| m.execution_modes.iter().any(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(mode)));
                assert_eq!(has_mode(ExecutionMode::DepthReplacing), matches!(output, Output::Depth16 | Output::Depth32));
                assert_eq!(has_mode(ExecutionMode::StencilRefReplacingEXT), output == Output::StencilReference);
                assert!(!has_mode(ExecutionMode::EarlyFragmentTests));
            }
        }
    }

    #[test]
    fn depthslice9_d16_integer_shader_exports_unconverted_halfword() {
        use spirv::Op;
        for sample_rate in [false, true] {
            let module = rspirv::dr::load_words(fragment(Output::Uint16, sample_rate, false, false)).unwrap();
            let output = module.annotations.iter().find(|i| {
                i.operands.get(1..) == Some(&[Operand::Decoration(Decoration::Location), Operand::LiteralBit32(0)])
            }).unwrap();
            let store = module.all_inst_iter().find(|i| i.class.opcode == Op::Store && i.operands.first() == output.operands.first()).unwrap();
            let halfword = module.all_inst_iter().find(|i| i.class.opcode == Op::BitFieldUExtract).unwrap();
            assert_eq!(store.operands[1], Operand::IdRef(halfword.result_id.unwrap()));
            let count = module.types_global_values.iter().find(|i| {
                i.result_id.map(Operand::IdRef).as_ref() == halfword.operands.get(2)
            }).unwrap();
            assert_eq!(count.operands, [Operand::LiteralBit32(16)]);
        }
    }
}
