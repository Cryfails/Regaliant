//! Utility fragment shader that moves one sample plane of a multisampled depth or stencil image to or from the multisampled colour image
//! that holds the same plane (the multisample half of the depth lend, `images/plane_msaa.rs`).
//!
//! The shader reads sample `s` of the source with `OpImageFetch` and its `Sample` operand and writes it where Vulkan puts sample `s` of the
//! destination: the sample index is the same on both sides, so no sample position is ever computed (Vulkan, Fragment Operations, Sample Mask
//! Test: "bit i of the sample mask is sample i"; SPIR-V `OpImageFetch`: the `Sample` image operand "identifies the sample number to fetch").
//! One shader per (source, output, sample-rate, float-exact) combination; the runtime makes each pipeline once, at its first use.
//!
//! Sources: the depth aspect of a depth image (a float), the stencil aspect (an unsigned integer, Vulkan Image Operations: the stencil aspect
//! of a depth/stencil format reads as an unsigned integer image), or a colour image of an unsigned integer format.
//! Outputs: a float colour attachment (the depth float as it is), an unsigned or signed 32-bit integer colour attachment (the float's bits), an
//! unsigned integer colour attachment (the stencil byte), the stencil reference (`FragStencilRefEXT`, VK_EXT_shader_stencil_export) or one bit
//! of the stencil byte (a pass that discards where the bit is clear; the pipeline's write mask picks the bit).
//!
//! Push words: [0] the sample (used when the pass is not run per sample: `sampleRateShading` not offered, one draw a sample with
//! `pSampleMask = 1 << sample`), [1] the stencil bit (0..7) of a `Bit` output. With `sample_rate` the sample is `SampleId` instead.
//! With `float32_exact` the module declares `DenormPreserve 32` and `SignedZeroInfNanPreserve 32` (SPV_KHR_float_controls), so a float that
//! only passes through (a denormal, a negative zero, an infinity, a NaN) is not flushed or changed (SPIR-V environment precision rules).

use super::{global, Assemble, Builder, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, Operand, SelectionControl, StorageClass, Word, spirv};

pub const PUSH_WORDS: usize = 2;

/// What the shader reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// The depth aspect of a depth image (sampled as a float).
    Depth,
    /// The stencil aspect of a depth/stencil image (sampled as an unsigned integer).
    Stencil,
    /// A colour image of an unsigned integer format (sampled as an unsigned integer).
    Colour,
}

/// What the shader writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    /// Location 0, a float: the depth value as it is.
    ColourF32,
    /// Location 0, an unsigned integer: the depth float's bits, or the stencil byte.
    ColourU32,
    /// Location 0, a signed integer: the depth float's bits.
    ColourI32,
    /// `FragStencilRefEXT`: the sampled byte becomes the stencil reference (the stencil test's REPLACE writes it).
    StencilRef,
    /// No output: the fragment is discarded where bit `push[1]` of the sampled byte is clear.
    StencilBit,
}

/// Whether a (source, output) pair is one the plane moves need: depth to a colour value, stencil to a colour byte, a colour byte to the stencil.
pub fn pair_exists(source: Source, output: Output) -> bool {
    matches!((source, output),
        (Source::Depth, Output::ColourF32 | Output::ColourU32 | Output::ColourI32)
        | (Source::Stencil, Output::ColourU32)
        | (Source::Colour, Output::StencilRef | Output::StencilBit))
}

pub fn fragment(source: Source, output: Output, sample_rate: bool, float32_exact: bool) -> Vec<u32> {
    assert!(pair_exists(source, output), "plane samples shader: {source:?} to {output:?} is not a plane move");
    fragment_module(source, output, sample_rate, float32_exact).expect("plane samples fragment SPIR-V")
}

fn fragment_module(source: Source, output: Output, sample_rate: bool, float32_exact: bool) -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    // Only a shader that moves a float needs the float controls: an integer source has none.
    let floats = source == Source::Depth && float32_exact;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    if sample_rate {
        b.capability(Capability::SampleRateShading);
    }
    if output == Output::StencilRef {
        b.capability(Capability::StencilExportEXT);
    }
    if floats {
        b.capability(Capability::SignedZeroInfNanPreserve);
        b.capability(Capability::DenormPreserve);
    }
    if output == Output::StencilRef {
        b.extension("SPV_EXT_shader_stencil_export");
    }
    if floats {
        b.extension("SPV_KHR_float_controls");
    }
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let boolt = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v4f = b.type_vector(f32t, 4);
    let v4u = b.type_vector(u32t, 4);
    let sampled_type = if source == Source::Depth { f32t } else { u32t };
    let texel_vec = if source == Source::Depth { v4f } else { v4u };
    // OpTypeImage: 2D, not a depth image (no comparison), not arrayed, multisampled, used with a sampler-less fetch (Sampled 1).
    let image_t = b.type_image(sampled_type, Dim::Dim2D, 0, 0, 1, 1, ImageFormat::Unknown, None);
    let p_image = b.type_pointer(None, StorageClass::UniformConstant, image_t);
    let image = global(&mut b, p_image, StorageClass::UniformConstant);
    b.decorate(image, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(image, Decoration::Binding, [lit(0)]);
    let pc = b.type_struct(vec![u32t; PUSH_WORDS]);
    b.decorate(pc, Decoration::Block, []);
    for i in 0..PUSH_WORDS as u32 {
        b.member_decorate(pc, i, Decoration::Offset, [lit(4 * i)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_word = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let pc = global(&mut b, p_pc, StorageClass::PushConstant);
    let p_in_v4 = b.type_pointer(None, StorageClass::Input, v4f);
    let coord = global(&mut b, p_in_v4, StorageClass::Input);
    b.decorate(coord, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::FragCoord)]);
    let sample_id = sample_rate.then(|| {
        let p = b.type_pointer(None, StorageClass::Input, i32t);
        let v = global(&mut b, p, StorageClass::Input);
        b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::SampleId)]);
        // Vulkan VUID-StandaloneSpirv-Flat-04744: a signed integer fragment input, SampleId included, is Flat.
        b.decorate(v, Decoration::Flat, []);
        v
    });
    let out = match output {
        Output::ColourF32 | Output::ColourU32 | Output::ColourI32 => {
            let ty = match output { Output::ColourF32 => f32t, Output::ColourU32 => u32t, _ => i32t };
            let p = b.type_pointer(None, StorageClass::Output, ty);
            let v = global(&mut b, p, StorageClass::Output);
            b.decorate(v, Decoration::Location, [lit(0)]);
            Some(v)
        }
        Output::StencilRef => {
            let p = b.type_pointer(None, StorageClass::Output, i32t);
            let v = global(&mut b, p, StorageClass::Output);
            b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::FragStencilRefEXT)]);
            Some(v)
        }
        Output::StencilBit => None,
    };
    let mut interface = vec![coord];
    interface.extend(sample_id);
    interface.extend(out);
    let k0 = b.constant_bit32(u32t, 0);
    let k1 = b.constant_bit32(u32t, 1);
    let ty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ty)?;
    b.begin_block(None)?;
    let word = |b: &mut Builder, k: Word| -> Result<Word, rspirv::dr::Error> {
        let p = b.access_chain(p_word, None, pc, [k])?;
        b.load(u32t, None, p, None, [])
    };
    let pc_sample = word(&mut b, k0)?;
    let pc_bit = word(&mut b, k1)?;
    let c = b.load(v4f, None, coord, None, [])?;
    let x = b.composite_extract(f32t, None, c, [0])?;
    let y = b.composite_extract(f32t, None, c, [1])?;
    let x = b.convert_f_to_s(i32t, None, x)?;
    let y = b.convert_f_to_s(i32t, None, y)?;
    let at = b.composite_construct(v2i, None, [x, y])?;
    // The sample: the invocation's own with sample-rate shading, else the one this draw's sample mask leaves.
    let sample = match sample_id {
        Some(v) => {
            let s = b.load(i32t, None, v, None, [])?;
            b.bitcast(u32t, None, s)?
        }
        None => pc_sample,
    };
    let img = b.load(image_t, None, image, None, [])?;
    let sample_i = b.bitcast(i32t, None, sample)?;
    let texel = b.image_fetch(texel_vec, None, img, at, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample_i)])?;
    let value = b.composite_extract(sampled_type, None, texel, [0])?;
    match output {
        Output::ColourF32 => b.store(out.unwrap(), value, None, [])?,
        Output::ColourU32 => {
            let v = if source == Source::Depth { b.bitcast(u32t, None, value)? } else { value };
            b.store(out.unwrap(), v, None, [])?
        }
        Output::ColourI32 => {
            let v = b.bitcast(i32t, None, value)?;
            b.store(out.unwrap(), v, None, [])?
        }
        Output::StencilRef => {
            let v = b.bitcast(i32t, None, value)?;
            b.store(out.unwrap(), v, None, [])?
        }
        Output::StencilBit => {
            let shifted = b.shift_right_logical(u32t, None, value, pc_bit)?;
            let bit = b.bitwise_and(u32t, None, shifted, k1)?;
            let set = b.i_not_equal(boolt, None, bit, k0)?;
            let (keep, discard) = (b.id(), b.id());
            b.selection_merge(keep, SelectionControl::NONE)?;
            b.branch_conditional(set, keep, discard, [])?;
            b.begin_block(Some(discard))?;
            b.kill()?;
            b.begin_block(Some(keep))?;
        }
    }
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::Fragment, f, "main", interface);
    b.execution_mode(f, ExecutionMode::OriginUpperLeft, []);
    // Vulkan Fragment Operations: FragStencilRefEXT replaces the stencil reference of the draw.
    if output == Output::StencilRef {
        b.execution_mode(f, ExecutionMode::StencilRefReplacingEXT, []);
    }
    if floats {
        b.execution_mode(f, ExecutionMode::SignedZeroInfNanPreserve, [32]);
        b.execution_mode(f, ExecutionMode::DenormPreserve, [32]);
    }
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spirv::Op;

    fn modules() -> Vec<(Source, Output, bool, bool, rspirv::dr::Module)> {
        let mut all = Vec::new();
        for source in [Source::Depth, Source::Stencil, Source::Colour] {
            for output in [Output::ColourF32, Output::ColourU32, Output::ColourI32, Output::StencilRef, Output::StencilBit] {
                if !pair_exists(source, output) { continue }
                for sample_rate in [false, true] {
                    for exact in [false, true] {
                        let words = fragment(source, output, sample_rate, exact);
                        all.push((source, output, sample_rate, exact, rspirv::dr::load_words(words).unwrap()));
                    }
                }
            }
        }
        all
    }

    #[test]
    fn plane_samples_shader_routes() {
        let all = modules();
        // Depth -> 3, Stencil -> 1, Colour -> 2 outputs, each at 4 (sample_rate, exact) pairs.
        assert_eq!(all.len(), (3 + 1 + 2) * 4);
        for (source, output, sample_rate, exact, m) in &all {
            let has_cap = |cap| m.capabilities.iter().any(|i| i.operands == [Operand::Capability(cap)]);
            let has_mode = |mode, word: Option<u32>| m.execution_modes.iter().any(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(mode))
                && word.is_none_or(|w| i.operands.get(2) == Some(&Operand::LiteralBit32(w))));
            let what = format!("{source:?} -> {output:?}, sample_rate {sample_rate}, exact {exact}");
            assert_eq!(has_cap(Capability::SampleRateShading), *sample_rate, "{what}");
            assert_eq!(has_cap(Capability::StencilExportEXT), *output == Output::StencilRef, "{what}");
            assert_eq!(has_mode(ExecutionMode::StencilRefReplacingEXT, None), *output == Output::StencilRef, "{what}");
            // The float controls are declared only where a float passes through and they were asked.
            let floats = *source == Source::Depth && *exact;
            assert_eq!(has_cap(Capability::DenormPreserve), floats, "{what}");
            assert_eq!(has_cap(Capability::SignedZeroInfNanPreserve), floats, "{what}");
            assert_eq!(has_mode(ExecutionMode::DenormPreserve, Some(32)), floats, "{what}");
            assert_eq!(has_mode(ExecutionMode::SignedZeroInfNanPreserve, Some(32)), floats, "{what}");
            // No fragment shader here writes depth or runs early tests.
            assert!(!has_mode(ExecutionMode::DepthReplacing, None) && !has_mode(ExecutionMode::EarlyFragmentTests, None), "{what}");
            // The image is multisampled, 2D, not arrayed, sampled with no sampler.
            let image = m.types_global_values.iter().find(|i| i.class.opcode == Op::TypeImage).expect("an image type");
            assert_eq!(image.operands[1], Operand::Dim(spirv::Dim::Dim2D), "{what}");
            assert_eq!(image.operands[3..6], [Operand::LiteralBit32(0), Operand::LiteralBit32(1), Operand::LiteralBit32(1)], "{what}");
            // One fetch, and it carries the Sample operand.
            let fetches: Vec<_> = m.all_inst_iter().filter(|i| i.class.opcode == Op::ImageFetch).collect();
            assert_eq!(fetches.len(), 1, "{what}");
            assert_eq!(fetches[0].operands[2], Operand::ImageOperands(spirv::ImageOperands::SAMPLE), "{what}");
            // SampleId is Flat, and present only with sample-rate shading.
            let sample_id = m.annotations.iter().any(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn)) && i.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::SampleId)));
            assert_eq!(sample_id, *sample_rate, "{what}");
            let flat = m.annotations.iter().any(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::Flat)));
            assert_eq!(flat, *sample_rate, "{what}");
            // The sampled type: a float for depth, an unsigned integer for the others.
            let sampled = &image.operands[0];
            let float_ty = m.types_global_values.iter().find(|i| i.class.opcode == Op::TypeFloat).and_then(|i| i.result_id);
            assert_eq!(*sampled == Operand::IdRef(float_ty.unwrap()), *source == Source::Depth, "{what}");
            // The bit pass discards, the others do not.
            assert_eq!(m.all_inst_iter().any(|i| i.class.opcode == Op::Kill), *output == Output::StencilBit, "{what}");
        }
    }

    #[test]
    fn plane_samples_pairs_are_exactly_the_plane_moves() {
        let mut n = 0;
        for source in [Source::Depth, Source::Stencil, Source::Colour] {
            for output in [Output::ColourF32, Output::ColourU32, Output::ColourI32, Output::StencilRef, Output::StencilBit] {
                n += usize::from(pair_exists(source, output));
            }
        }
        assert_eq!(n, 6);
        assert!(!pair_exists(Source::Depth, Output::StencilRef) && !pair_exists(Source::Colour, Output::ColourF32));
    }
}
