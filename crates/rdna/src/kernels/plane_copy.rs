//! The pixel stage of a depth or stencil copy draw (`DB_RENDER_CONTROL.DEPTH_COPY` and `STENCIL_COPY`, covdbs4): it fetches the bound depth or stencil
//! plane at the fragment's own pixel (and covered sample) and writes the value as the colour of Location 0.
//!
//! The PS5 result (radeonsi `si_blit.c` `si_blit_dbcb_copy`, `si_state.c` `si_emit_db_render_state`, quoted in `depth_block.rs`): the draw writes the plane's
//! value at each pixel and sample its geometry covers into the bound colour surface. The PC way is this fragment stage: `OpImageFetch` of the plane's
//! sampled view, the plane read in a read-only layout while the draw runs (the same image is the draw's depth attachment, read-only for that plane).
//!
//! One kernel per (plane, multisampled, arrayed, float-exact) combination, descriptor set 1 binding 0 (the program's own set is set 0: the form's objects
//! are made against both, `native_frame::forms`). No push constants (the push ranges are the program's), no sample-rate shading: the draw's sample mask
//! (the game's `PA_SC_AA_MASK`) leaves exactly one sample covered, and `SampleMask` input word 0 names it: its lowest set bit is the sample to fetch
//! (Vulkan, Fragment Operations: the sample mask test comes before fragment shading, and the `SampleMask` input is "the coverage as calculated by fragment
//! operations that executed prior to fragment shading"; GLSL.std.450 `FindILsb`). A one-sample plane is fetched at Lod 0 (SPIR-V `OpImageFetch`).
//! An arrayed kernel fetches the layer named by the `Layer` input (capability Geometry in a fragment shader before SPIR-V 1.5), the layer of the draw's own
//! layered rendering; the colour and the plane views both start at their own base layer, so the relative layer is the same index in both.
//! With `float32_exact` a depth kernel declares `DenormPreserve 32` and `SignedZeroInfNanPreserve 32` (SPV_KHR_float_controls), so the float that only
//! passes through is not flushed (SPIR-V environment, Precision), as `plane_samples` does.
//!
//! Sources: the depth aspect of a depth image reads as a float and the stencil aspect as an unsigned integer (Vulkan, Image Operations); the outputs are the
//! plane's own type: a float for the depth, an unsigned 32-bit integer for the stencil byte (the colour attachment's own conversion does the rest).

use super::{global, Assemble, Builder, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, Operand, StorageClass, spirv};

/// The plane a copy reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Plane {
    /// The depth aspect, a float, written to a float Location 0.
    Depth,
    /// The stencil aspect, an unsigned integer, written to an unsigned integer Location 0.
    Stencil,
}

/// One pixel stage of the copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CopyKernel {
    pub plane: Plane,
    /// The plane has more than one sample (the fetch takes the covered sample).
    pub ms: bool,
    /// The plane view is a 2D array and the draw is a layered one (the fetch takes the `Layer` input).
    pub arrayed: bool,
    /// The module declares the 32-bit float controls (the device offers both; only a depth kernel has a float to keep).
    pub float32_exact: bool,
}

impl CopyKernel {
    /// Every kernel the engine can ask for: 2 planes x 2 sample forms x 2 array forms x 2 float forms.
    pub fn all() -> impl Iterator<Item = CopyKernel> {
        [Plane::Depth, Plane::Stencil].into_iter().flat_map(|plane| {
            [false, true].into_iter().flat_map(move |ms| {
                [false, true].into_iter().flat_map(move |arrayed| {
                    [false, true].into_iter().map(move |float32_exact| CopyKernel { plane, ms, arrayed, float32_exact })
                })
            })
        })
    }
}

/// GLSL.std.450 `FindILsb`.
const FIND_ILSB: u32 = 73;

pub fn fragment(k: CopyKernel) -> Vec<u32> {
    fragment_module(k).expect("plane copy fragment SPIR-V")
}

fn fragment_module(k: CopyKernel) -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    let floats = k.plane == Plane::Depth && k.float32_exact;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    if k.arrayed {
        // Vulkan, Interfaces: the Layer input of a fragment shader needs capability Geometry (or ShaderLayer from SPIR-V 1.5 / Vulkan 1.2).
        b.capability(Capability::Geometry);
    }
    if floats {
        b.capability(Capability::SignedZeroInfNanPreserve);
        b.capability(Capability::DenormPreserve);
        b.extension("SPV_KHR_float_controls");
    }
    let glsl = k.ms.then(|| b.ext_inst_import("GLSL.std.450"));
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v3i = b.type_vector(i32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let v4u = b.type_vector(u32t, 4);
    let sampled_type = if k.plane == Plane::Depth { f32t } else { u32t };
    let texel_vec = if k.plane == Plane::Depth { v4f } else { v4u };
    // OpTypeImage: 2D, not a depth image (no comparison), arrayed and multisampled as asked, used with a sampler-less fetch (Sampled 1).
    let image_t = b.type_image(sampled_type, Dim::Dim2D, 0, u32::from(k.arrayed), u32::from(k.ms), 1, ImageFormat::Unknown, None);
    let p_image = b.type_pointer(None, StorageClass::UniformConstant, image_t);
    let image = global(&mut b, p_image, StorageClass::UniformConstant);
    b.decorate(image, Decoration::DescriptorSet, [lit(1)]);
    b.decorate(image, Decoration::Binding, [lit(0)]);
    let p_in_v4 = b.type_pointer(None, StorageClass::Input, v4f);
    let coord = global(&mut b, p_in_v4, StorageClass::Input);
    b.decorate(coord, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::FragCoord)]);
    let k0 = b.constant_bit32(u32t, 0);
    let k1 = b.constant_bit32(u32t, 1);
    let mask_in = k.ms.then(|| {
        let arr = b.type_array(u32t, k1);
        let p = b.type_pointer(None, StorageClass::Input, arr);
        let v = global(&mut b, p, StorageClass::Input);
        b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::SampleMask)]);
        // Vulkan VUID-StandaloneSpirv-Flat-04744: an integer fragment input is Flat.
        b.decorate(v, Decoration::Flat, []);
        v
    });
    let layer_in = k.arrayed.then(|| {
        let p = b.type_pointer(None, StorageClass::Input, i32t);
        let v = global(&mut b, p, StorageClass::Input);
        b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
        b.decorate(v, Decoration::Flat, []);
        v
    });
    let out_t = if k.plane == Plane::Depth { f32t } else { u32t };
    let p_out = b.type_pointer(None, StorageClass::Output, out_t);
    let out = global(&mut b, p_out, StorageClass::Output);
    b.decorate(out, Decoration::Location, [lit(0)]);
    let mut interface = vec![coord];
    interface.extend(mask_in);
    interface.extend(layer_in);
    interface.push(out);
    let ty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ty)?;
    b.begin_block(None)?;
    let c = b.load(v4f, None, coord, None, [])?;
    let x = b.composite_extract(f32t, None, c, [0])?;
    let y = b.composite_extract(f32t, None, c, [1])?;
    let x = b.convert_f_to_s(i32t, None, x)?;
    let y = b.convert_f_to_s(i32t, None, y)?;
    let at = match layer_in {
        Some(v) => {
            let layer = b.load(i32t, None, v, None, [])?;
            b.composite_construct(v3i, None, [x, y, layer])?
        }
        None => b.composite_construct(v2i, None, [x, y])?,
    };
    let img = b.load(image_t, None, image, None, [])?;
    let texel = match mask_in {
        Some(v) => {
            // The covered sample: the lowest set bit of the coverage word (the draw's sample mask leaves one).
            let p_word = b.type_pointer(None, StorageClass::Input, u32t);
            let w = b.access_chain(p_word, None, v, [k0])?;
            let mask = b.load(u32t, None, w, None, [])?;
            let low = b.ext_inst(u32t, None, glsl.expect("ms imports GLSL.std.450"), FIND_ILSB, [Operand::IdRef(mask)])?;
            let sample = b.bitcast(i32t, None, low)?;
            b.image_fetch(texel_vec, None, img, at, Some(ImageOperands::SAMPLE), [Operand::IdRef(sample)])?
        }
        None => {
            let lod = b.constant_bit32(i32t, 0);
            b.image_fetch(texel_vec, None, img, at, Some(ImageOperands::LOD), [Operand::IdRef(lod)])?
        }
    };
    let value = b.composite_extract(sampled_type, None, texel, [0])?;
    b.store(out, value, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::Fragment, f, "main", interface);
    b.execution_mode(f, ExecutionMode::OriginUpperLeft, []);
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

    /// Covdbs4: every kernel of the copy (2 planes x multisampled x arrayed x float-exact, 16 in all) is a valid module with one fetch, the plane's image
    /// type at set 1 binding 0, the sample operand or the Lod only where the plane is multisampled or not, the Layer input and the Geometry capability only
    /// when arrayed, the float controls only on an exact depth kernel, no push constant, no kill, no depth export and no early tests.
    #[test]
    fn covdbs4_plane_copy_kernel_variants() {
        let all: Vec<_> = CopyKernel::all().collect();
        assert_eq!(all.len(), 16);
        for k in all {
            let m = rspirv::dr::load_words(fragment(k)).unwrap();
            let what = format!("{k:?}");
            let has_cap = |cap| m.capabilities.iter().any(|i| i.operands == [Operand::Capability(cap)]);
            let has_mode = |mode, word: Option<u32>| m.execution_modes.iter().any(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(mode))
                && word.is_none_or(|w| i.operands.get(2) == Some(&Operand::LiteralBit32(w))));
            let floats = k.plane == Plane::Depth && k.float32_exact;
            assert_eq!(has_cap(Capability::Geometry), k.arrayed, "{what}");
            assert_eq!(has_cap(Capability::DenormPreserve), floats, "{what}");
            assert_eq!(has_cap(Capability::SignedZeroInfNanPreserve), floats, "{what}");
            assert_eq!(has_mode(ExecutionMode::DenormPreserve, Some(32)), floats, "{what}");
            assert_eq!(has_mode(ExecutionMode::SignedZeroInfNanPreserve, Some(32)), floats, "{what}");
            assert!(!has_cap(Capability::SampleRateShading), "{what}");
            assert!(!has_mode(ExecutionMode::DepthReplacing, None) && !has_mode(ExecutionMode::EarlyFragmentTests, None), "{what}");
            assert!(m.all_inst_iter().all(|i| i.class.opcode != Op::Kill), "{what}");
            // The image: 2D, depth 0, arrayed and multisampled as asked, sampled 1; float for the depth, unsigned integer for the stencil.
            let image = m.types_global_values.iter().find(|i| i.class.opcode == Op::TypeImage).expect("an image type");
            assert_eq!(image.operands[1], Operand::Dim(spirv::Dim::Dim2D), "{what}");
            assert_eq!(image.operands[2], Operand::LiteralBit32(0), "{what}");
            assert_eq!(image.operands[3], Operand::LiteralBit32(u32::from(k.arrayed)), "{what}");
            assert_eq!(image.operands[4], Operand::LiteralBit32(u32::from(k.ms)), "{what}");
            assert_eq!(image.operands[5], Operand::LiteralBit32(1), "{what}");
            let float_ty = m.types_global_values.iter().find(|i| i.class.opcode == Op::TypeFloat).and_then(|i| i.result_id);
            assert_eq!(image.operands[0] == Operand::IdRef(float_ty.unwrap()), k.plane == Plane::Depth, "{what}");
            // One fetch with the Sample operand (multisampled) or the Lod operand.
            let fetches: Vec<_> = m.all_inst_iter().filter(|i| i.class.opcode == Op::ImageFetch).collect();
            assert_eq!(fetches.len(), 1, "{what}");
            let operand = if k.ms { spirv::ImageOperands::SAMPLE } else { spirv::ImageOperands::LOD };
            assert_eq!(fetches[0].operands[2], Operand::ImageOperands(operand), "{what}");
            // The inputs: SampleMask only when multisampled, Layer only when arrayed, both Flat; no SampleId.
            let builtins: Vec<_> = m.annotations.iter().filter(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))).map(|i| i.operands[2].clone()).collect();
            assert_eq!(builtins.contains(&Operand::BuiltIn(BuiltIn::SampleMask)), k.ms, "{what}");
            assert_eq!(builtins.contains(&Operand::BuiltIn(BuiltIn::Layer)), k.arrayed, "{what}");
            assert!(!builtins.contains(&Operand::BuiltIn(BuiltIn::SampleId)), "{what}");
            let flats = m.annotations.iter().filter(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::Flat))).count();
            assert_eq!(flats, usize::from(k.ms) + usize::from(k.arrayed), "{what}");
            // The binding: set 1, binding 0; no push constant.
            let sets: Vec<_> = m.annotations.iter().filter(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::DescriptorSet))).map(|i| i.operands[2].clone()).collect();
            assert_eq!(sets, [Operand::LiteralBit32(1)], "{what}");
            assert!(m.types_global_values.iter().all(|i| i.class.opcode != Op::Variable || i.operands[0] != Operand::StorageClass(StorageClass::PushConstant)), "{what}");
            // The multisampled kernel takes the covered sample with FindILsb (GLSL.std.450 73) and no other extended instruction.
            let ext: Vec<_> = m.all_inst_iter().filter(|i| i.class.opcode == Op::ExtInst).collect();
            assert_eq!(ext.len(), usize::from(k.ms), "{what}");
            if k.ms {
                assert_eq!(ext[0].operands[1], Operand::LiteralExtInstInteger(FIND_ILSB), "{what}");
            }
            // The output: one Location 0, the plane's type.
            let out_ty = if k.plane == Plane::Depth { float_ty } else { m.types_global_values.iter().find(|i| i.class.opcode == Op::TypeInt && i.operands[1] == Operand::LiteralBit32(0)).and_then(|i| i.result_id) };
            let outs: Vec<_> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(StorageClass::Output)).collect();
            assert_eq!(outs.len(), 1, "{what}");
            let ptr = m.types_global_values.iter().find(|i| i.result_id == outs[0].result_type).unwrap();
            assert_eq!(ptr.operands[1], Operand::IdRef(out_ty.unwrap()), "{what}");
        }
    }
}
